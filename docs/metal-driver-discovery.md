# System-wide Metal driver discovery

**Decision for stock macOS 27.2.1** — Keep KIR integration explicit. Reopen
system-wide registration if Apple provides a way to publish an accelerator
and distribute its companion bundle. We traced a private loading path.
Publishing a second device would still leave selection up to Metal and the app.

## What the M1 Ultra did

We traced our own [discovery probe](../benchmarks/metal/device-discovery.m)
on Mac13,2, macOS 27.2.1 (26B131), arm64, SDK 27.2. The Metal framework
UUID was `4309245A-A57C-32FE-A6F9-54918647F25D`. The table combines public
results with read-only LLDB observations in fresh processes.

| First API called | Metal's `_deviceArray` before → after `MTLAddDevice` | Devices returned | Default |
|---|---:|---:|---|
| `MTLCopyAllDevices` | 0 → 1 | 1 | Apple M1 Ultra |
| `MTLCreateSystemDefaultDevice` | 0 → 1 | 1 | Apple M1 Ultra |

Both processes returned the same [registry ID](https://developer.apple.com/documentation/metal/mtldevice/registryid).
The probe used that ID to find the exact IOKit service. The ID identifies
the GPU across processes. Each process built its own list.

1. **Discovery.** Both entry points reached `MTLRegisterDevices`.
   `MTLIOAccelServiceGlobalContext` called `IOServiceMatching("IOAccelerator")`.
   The matching service was `AGXAcceleratorG13X` from `com.apple.AGXG13X`.
   It reported conformance to both `IOAccelerator` and `IOGPU`.
2. **Bundle lookup.** `getMetalPluginClassForService` read `MetalPluginName`
   and passed `AGXMetalG13X` to `gpu_bundle_find_trusted`. The resolver's
   search table includes `/Library/GPUBundles`, which was empty on this Mac.
   Metal requested a specific name from an existing service. We saw no scan
   for independent providers. See [bundle eligibility](#bundle-eligibility).
3. **Device construction.** The service's `MetalPluginClassName` was
   `AGXG13XDevice`. Foundation loaded that class from
   `/System/Library/Extensions/AGXMetalG13X.bundle`. The class received
   `initWithAcceleratorPort:`. The bundle's `NSPrincipalClass` was
   `AGXPrincipalDevice`, so the plist alone would have predicted the wrong class.
4. **Process registration.** `MTLIOAccelService` passed the constructed
   object to `MTLAddDevice`. Metal exports this symbol and the SDK lists
   it in `Metal.tbd`, but the public headers omit it. The implementation checks `MTLDevice`
   and private `MTLDeviceSPI` conformance. The Apple object reported both.
   The add and enumeration routines access the same process-local
   `_deviceArray`. We observed the framework's own call. We found no evidence
   that it publishes an IOKit service or changes another client's list.
5. **Default selection.** On this display session,
   `MTLCreateSystemDefaultDevice` consulted SkyLight's
   `SLSDisplayCopyCurrentMetalDevice`, which called `MTLCopyAllDevices`.
   The main display's device, the default device and the sole enumerated
   device shared one registry ID in both runs. A single-GPU trace cannot
   establish priority on multi-GPU or headless systems.

## Bundle eligibility

Apple's published [GPU staging code](https://github.com/apple-oss-distributions/kext_tools/blob/main/staging.m#L18-L31)
uses `/Library/GPUBundles` to stage GPU companion bundles associated with
a kernel extension. Its historical signing rule specifically covers Apple
and NVIDIA. [The staging routine](https://github.com/apple-oss-distributions/kext_tools/blob/main/staging.m#L596-L655)
reads the extension's companion lists. This explains the directory's purpose
and supplies no evidence that an ordinary Developer ID qualifies today.

On 26B131, `pkgutil --file-info /Library/GPUBundles` attributed the empty
directory to `com.apple.files.data-template`. None of the extension manifests
below contained either historical companion key. We did not attempt an
installation. The current signing policy for a prospective partner remains
unknown.

## Can DriverKit publish the accelerator?

[IOServiceMatching](https://developer.apple.com/documentation/iokit/1514687-ioservicematching)
matches a class and its subclasses. [DriverKit's default IOClass](https://developer.apple.com/documentation/bundleresources/information-property-list/ioclass)
is `IOUserService`. [RegisterService](https://developer.apple.com/documentation/driverkit/ioservice/registerservice)
announces a running service. It preserves the service's class hierarchy.
Our probe measured two separate branches using IOKit's superclass query.

```text
IOService
├── IOAccelerator → IOGPU → AGXAccelerator → AGXFamilyAccelerator
│                          → AGXAcceleratorG13 → AGXAcceleratorG13X
└── IOUserService
```

| Class query | Matches | Conform to IOAccelerator | Match default GPU ID |
|---|---:|---:|---:|
| IOAccelerator | 1 | 1 | 1 |
| IOGPU | 1 | 1 | 1 |
| IOUserService | 6 | 0 | 0 |

Adding metadata to a generic service would leave the class mismatch intact.
The development sandbox provided a useful control. The same probe could
see one accelerator through IOKit while Metal returned zero devices there.
We did not isolate the cause of the sandbox difference.

The [manifest inventory](../benchmarks/metal/provider_inventory.py) includes
nested bundles and all architecture variants. It counts declarations on disk,
including drivers for other machines. A candidate declares the
`IOAccelerator` match category, `MetalPluginName` or `MetalPluginClassName`.

| System directory | Manifests | Personalities | Candidate personalities | With plug-in name |
|---|---:|---:|---:|---:|
| Extensions | 859 | 2,429 | 21 | 18 |
| DriverExtensions | 22 | 179 | 0 | 0 |

The 21 candidates came from 14 AGX kernel extensions and Apple's guest
GPU extension. The macOS 27.2 kernel SDK declares `IOAccelerator` in
`IOKit/graphics/IOAccelerator.h`. The separate DriverKit 27.0 SDK had
13 frameworks and no accelerator interface in the 1,952 files searched.
`VideoDriverKit` serves CoreVideo streams. A custom kernel extension would
carry [separate Apple silicon deployment requirements](https://support.apple.com/guide/security/securely-extending-the-kernel-sec8e454101b/web)
and would leave Metal bundle eligibility unresolved.

## How much Metal do our clients use?

The stock device's class and superclasses contained these Objective-C
instance methods. We deduplicated selector names across inherited Metal
protocols and removed `MTLDevice` selectors from the private row.

| Protocol | Required declarations | Optional declarations | Required present | Optional present |
|---|---:|---:|---:|---:|
| MTLDevice | 138 | 2 | 138 | 2 |
| MTLDeviceSPI additions | 417 | 80 | 417 | 69 |

These are runtime metadata counts for this build. They establish neither
which calls the loader makes nor how many methods a provider must implement
for one workload.

Clang found **25 distinct protocol and selector pairs** across
[metal.m](../benchmarks/metal/metal.m) (20) and
[scaling_metal.m](../benchmarks/cuda/scaling_metal.m) (24).
The inventory covers `main` and the compilation helper in each file,
including property reads and all branches. It excludes C functions,
concrete options classes, indirect framework calls and implicit obligations
such as keeping buffers alive until completion.

| Receiver | Pairs | Work for a compute adapter |
|---|---:|---|
| MTLDevice | 7 | Identify the device, load source or libraries, create queues, buffers and pipelines |
| MTLLibrary | 2 | Resolve normal and specialized functions |
| MTLComputePipelineState | 2 | Report execution width and threadgroup limit |
| MTLBuffer | 1 | Expose shared storage |
| MTLCommandQueue | 1 | Create command buffers |
| MTLComputeCommandEncoder | 5 | Bind pipelines, buffers, offsets and constants, dispatch and finish encoding |
| MTLCommandBuffer | 7 | Encode, commit, wait and expose completion, errors and GPU times |

Both clients now build against the [opt-in KIR compute adapter](metal-compute-adapter.md).
The adapter implements the calls above on its own protocols. The benchmark
compares the entire output arena, including unchanged bytes, with the same
reference used by Apple Metal. The two clients exercise only a small part of Metal.

## What this means for KIR

Apple documents [enumeration](https://developer.apple.com/documentation/metal/mtlcopyalldevices%28%29)
and [default selection](https://developer.apple.com/documentation/metal/mtlcreatesystemdefaultdevice%28%29)
separately. The SDK's observer API reports changes to callers. We found no
public Metal provider registration in [DriverKit](https://developer.apple.com/documentation/driverkit)
or compiler replacement in [MTL4CompilerDescriptor](https://developer.apple.com/documentation/metal/mtl4compilerdescriptor).
Apple describes its GPU driver integration policy in the
[macOS GPU drivers section of its Intel eGPU guidance](https://support.apple.com/en-us/102363).

Apple ships a second example. Its `AppleParavirtGPUIOGPUFamily.kext`
advertises `AppleParavirtGPUMetalIOGPUFamily` and `AppleParavirtDevice`.
[Paravirtualized Graphics](https://developer.apple.com/documentation/paravirtualizedgraphics)
provides a guest driver for a VM. These are plist observations only.
We did not run a guest or find a host provider API there.

## What would demonstrate transparency?

- **Publication.** An authorized third-party accelerator and its bundle
  appear in two unmodified Metal clients on a stock Mac.
- **Selection.** A default-only client selects it without application changes.
  Clients that explicitly choose a device remain a separate case.
- **Compatibility.** A representative application can create libraries,
  resources, pipelines and queues with correct synchronization and results.
  [Metal objects belong to a device](https://developer.apple.com/documentation/metal/mtldevice).
  The adapter handles one linked compute library format through the
  [AIR importer](air.md). Applications must explicitly select it and use
  its own buffers, queues and pipelines.

## Reproduce

Run from the repository root in a GPU-visible macOS session. The development
sandbox here returned zero devices. The probe creates no command queue and
submits no work. No driver installation or system configuration changes are involved.

```sh
mkdir -p target/metal-discovery
xcrun clang -g -O0 -Wall -Wextra -Werror -fobjc-arc \
  -framework Foundation -framework CoreGraphics -framework Metal -framework IOKit \
  benchmarks/metal/device-discovery.m -o target/metal-discovery/probe
target/metal-discovery/probe --audit
target/metal-discovery/probe --default-first --audit
python3 -B benchmarks/metal/provider_inventory.py
python3 -B -m unittest discover -s benchmarks/metal
```

For the SDK comparison, inspect the installed Xcode DriverKit SDK separately.
The final search returned zero matches on the tested SDK.

```sh
dk=$(DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun --sdk driverkit --show-sdk-path)
ls "$dk/System/DriverKit/System/Library/Frameworks"
rg -i 'IOAccelerator|IOGPU|MetalPluginName|MetalPluginClassName|GPUBundles|GPUDriverKit' \
  "$dk" -g '*.h' -g '*.iig' -g '*.tbd' -g '*.swiftinterface' --stats
```

For the discovery trace, run the following on arm64. Private symbols and
calling conventions can change between OS builds.

```sh
xcrun lldb -b -o 'settings set target.disable-aslr false' \
  -o 'br set -n MTLRegisterDevices -n getMetalPluginClassForService -n MTLAddDevice -n SLSDisplayCopyCurrentMetalDevice -C "bt 5" -G true' \
  -o 'br set -n IOServiceMatching -n gpu_bundle_find_trusted -C "memory read -f s -c 1 $x0" -C "bt 5" -G true' \
  -o run -- target/metal-discovery/probe --default-first
```

To repeat the list measurement, start `xcrun lldb -- target/metal-discovery/probe`
with and without `--default-first` and run these LLDB commands.

```text
settings set target.disable-aslr false
breakpoint set -n MTLAddDevice
run
script sym = lldb.target.FindSymbols("_deviceArray")[0].symbol
script ptr = sym.GetStartAddress().GetLoadAddress(lldb.target)
script show = "expression -l objc -- (unsigned long)[(id)*(void **)" + hex(ptr) + " count]"
script lldb.debugger.HandleCommand(show)
thread step-out
script lldb.debugger.HandleCommand(show)
continue
```
