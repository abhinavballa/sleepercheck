// Boots one throwaway Linux guest and prints its console. The guest gets a CPU and memory limit, disks, random numbers and
// an output-only serial console. No network, shared folders, sockets, clipboard, USB, keyboard or screen: those devices are never created.
//
//   helper [--check] --cpus N --memory BYTES --kernel FILE --initrd FILE --cmdline TEXT (--ro|--rw SERIAL=FILE)...
//
// Exit code: 0 the guest switched itself off, 1 it couldn't start or broke, 2 it was stopped (signal, or stdin closed).
import Foundation
import Virtualization

func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(1) }

let config = VZVirtualMachineConfiguration()
var kernel: String?, initrd: String?, cmdline = "", check = false
var disks: [String] = [], args = Array(CommandLine.arguments.dropFirst())[...]

func value(_ flag: String) -> String { guard let v = args.popFirst() else { fail("\(flag) needs a value") }; return v }
func number(_ flag: String) -> UInt64 { let v = value(flag); guard let n = UInt64(v) else { fail("\(flag): not a number: \(v)") }; return n }

while let a = args.popFirst() {
  switch a {
  case "--check": check = true
  case "--cpus": config.cpuCount = Int(min(max(number(a), UInt64(VZVirtualMachineConfiguration.minimumAllowedCPUCount)), UInt64(VZVirtualMachineConfiguration.maximumAllowedCPUCount)))
  case "--memory": config.memorySize = number(a)
  case "--kernel": kernel = value(a)
  case "--initrd": initrd = value(a)
  case "--cmdline": cmdline = value(a)
  case "--ro", "--rw":
    let p = value(a).split(separator: "=", maxSplits: 1).map(String.init)
    guard p.count == 2 else { fail("\(a) needs SERIAL=FILE") }
    do {
      // .cached, on every disk: .automatic turns the Mac's own caching off, and then macOS (15.6.1 and 27.2.1 at least) forgets guest memory. A 4 KB read
      // from a hole of a sparse file marks the whole 16 KB page it lands in as unchanged, so a Mac short of memory drops the page and the guest finds zeros:
      // in replies, weights or the kernel. github.com/utmapp/UTM/issues/4840. Our scratch and result disks are sparse, and a model file may be.
      // .none: nothing on these disks has to survive a power cut
      let d = VZVirtioBlockDeviceConfiguration(attachment: try VZDiskImageStorageDeviceAttachment(
        url: URL(fileURLWithPath: p[1]), readOnly: a == "--ro", cachingMode: .cached, synchronizationMode: .none))
      try VZVirtioBlockDeviceConfiguration.validateBlockDeviceIdentifier(p[0])
      d.blockDeviceIdentifier = p[0]; config.storageDevices.append(d); disks.append(p[0] + ":" + a.dropFirst(2))
    } catch { fail("disk \(p[0]): \(error.localizedDescription)") }
  default: fail("unknown argument \(a)")
  }
}
guard let kernel else { fail("--kernel is missing") }
let boot = VZLinuxBootLoader(kernelURL: URL(fileURLWithPath: kernel))
boot.commandLine = cmdline
if let initrd { boot.initialRamdiskURL = URL(fileURLWithPath: initrd) }
config.bootLoader = boot
let console = VZVirtioConsoleDeviceSerialPortConfiguration()
console.attachment = VZFileHandleSerialPortAttachment(fileHandleForReading: nil, fileHandleForWriting: FileHandle.standardOutput)
config.serialPorts = [console]
config.entropyDevices = [VZVirtioEntropyDeviceConfiguration()]  // random numbers from this Mac; without them the guest waits seconds for its own
do { try config.validate() } catch { fail("configuration: \(error.localizedDescription)") }

if check {  // what the guest would see, read back from the configuration itself
  var c: [String: Any] = ["disks": disks, "caching": config.storageDevices.map { ["automatic", "uncached", "cached"][($0.attachment as! VZDiskImageStorageDeviceAttachment).cachingMode.rawValue] }, "cpus": config.cpuCount, "memory": config.memorySize, "serial": config.serialPorts.count, "entropy": config.entropyDevices.count, "network": config.networkDevices.count,
    "shared": config.directorySharingDevices.count, "sockets": config.socketDevices.count, "consoles": config.consoleDevices.count, "keyboards": config.keyboards.count,
    "pointing": config.pointingDevices.count, "graphics": config.graphicsDevices.count, "audio": config.audioDevices.count, "usb": 0]
  if #available(macOS 15.0, *) { c["usb"] = config.usbControllers.count }
  FileHandle.standardOutput.write(try! JSONSerialization.data(withJSONObject: c)); exit(0)
}

final class Watcher: NSObject, VZVirtualMachineDelegate {
  func guestDidStop(_ vm: VZVirtualMachine) { exit(0) }
  func virtualMachine(_ vm: VZVirtualMachine, didStopWithError error: Error) { fail("the guest broke: \(error.localizedDescription)") }
}
let vm = VZVirtualMachine(configuration: config), watcher = Watcher()
vm.delegate = watcher

func stop() {
  DispatchQueue.main.asyncAfter(deadline: .now() + 2) { exit(2) }  // the guest can't outlive this process anyway
  if vm.canStop { vm.stop { _ in exit(2) } } else { exit(2) }
}
var sources: [DispatchSourceProtocol] = []
for s in [SIGTERM, SIGINT, SIGHUP] {
  signal(s, SIG_IGN)
  let src = DispatchSource.makeSignalSource(signal: s, queue: .main); src.setEventHandler(handler: stop); src.resume(); sources.append(src)
}
let parent = DispatchSource.makeReadSource(fileDescriptor: 0, queue: .main)  // the scanner holds the other end; it closing means the scanner is gone
parent.setEventHandler { var b = [UInt8](repeating: 0, count: 64); if read(0, &b, 64) <= 0 { stop() } }
parent.resume(); sources.append(parent)

vm.start { r in if case .failure(let e) = r { fail("could not start: \(e.localizedDescription)") } }
dispatchMain()
