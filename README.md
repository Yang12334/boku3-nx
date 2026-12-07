<div align="center">

![Nintendo Switch](https://img.shields.io/badge/Nintendo%20Switch-homebrew-E60012)
![deko3d](https://img.shields.io/badge/graphics-deko3d-5E5E5E)
![PS3](https://img.shields.io/badge/PS3-BCJS30010-003791)
[![Bilibili](https://img.shields.io/badge/Bilibili-%E4%BD%9C%E8%80%85%E4%B8%BB%E9%A1%B5-00A1D6?logo=bilibili&logoColor=white)](https://space.bilibili.com/479464750?spm_id_from=333.1007.0.0)

### [安装说明](#安装与游玩) · [按键映射](#按键映射) · [性能表现](#性能表现与默认频率) · [源码编译](#从源码编译) · [作者 B 站](https://space.bilibili.com/479464750?spm_id_from=333.1007.0.0)

</div>

<h1 align="center">我的暑假3（ぼくのなつやすみ3 -北国篇-）— Nintendo Switch 移植版</h1>

PS3 原版 **《我的暑假3（BCJS30010）》** 的 Nintendo Switch 原生移植版（`boku3-nx`）。

**这不是模拟器。** 本项目通过 [ps3recomp](third_party/ps3recomp) 将游戏原版 PPU 主程序与 SPU 任务离线静态重编译为原生 ARM64 代码，并由基于 [devkitPro deko3d](https://github.com/devkitPro/deko3d) 打造的定制 RSX 原生图形后端直接渲染，在 **Nintendo Switch 官方默认频率（无自动超频）** 下以 **30 FPS** 为目标运行。

> [!NOTE]
> 本仓库与 Release **不包含任何游戏原版受版权保护的文件**。游玩前请自备合法获取的 PS3《我的暑假3（BCJS30010）》光盘镜像（`.iso`）或已解包的游戏目录（`PS3_GAME/USRDIR/` 及解密后的 `EBOOT.ELF`）。

---

## 安装与游玩

1. 从本仓库的 **Releases** 下载最新的 `boku3_nx.nro`。
2. 从您自己的 PS3 原版光盘镜像（`.iso`）中提取出 `PS3_GAME/USRDIR/` 完整目录。
3. 将原版 `PS3_GAME/USRDIR/EBOOT.BIN` 解密为未加密的 **`EBOOT.ELF`**（可使用 RPCS3、PS3Tools / `scetool` 等工具；仅解压原版 ISO 是不够的，程序无法直接读取加密的 `EBOOT.BIN`）。
4. 在 Switch TF 卡上创建 `/switch/boku3-nx/` 目录，并按如下结构放入文件：

```text
/switch/boku3-nx/
  boku3_nx.nro             (从 Releases 下载的移植主程序，已内置 270 个预编译着色器)
  EBOOT.ELF                (必需：由原版 EBOOT.BIN 解密得到的未加密 ELF，不可删除！)
  USRDIR/                  (必需：从原版 ISO 的 PS3_GAME/USRDIR 提取的完整资源目录)
  gamedata/                (首次运行/存档后自动生成的存档目录)
  boku3_nx.cfg             (自动保存的配置文件，记录 show_fps=1/0 等设置)
  boku3_nx.log             (运行时自动生成的日志，无需手动创建)
```

### 启动方式

必须以**全内存模式**启动，**切勿使用相册（Applet）模式**（低内存环境下无法预留 PS3 所需的 4 GiB 虚拟地址空间）：

- **Title Takeover（推荐）**：在 Switch 桌面 **按住 `R` 键不放** 点击任意已安装的游戏进入全内存版 Homebrew Menu，然后选择 `boku3_nx.nro` 启动。
- **桌面图标 Forwarder（支持第 4 核心加速）**：可使用 [Sphaira](https://github.com/NaGaa95/sphaira/releases) 为 `boku3_nx.nro` 生成桌面启动图标（注意保留标准 39-bit 地址空间配置）。若生成 Forwarder 时开启了 **第 4 核心（Core 3）权限**（`CoreMask = 0xF`），程序会在启动时自动识别并启用 **4 核调度**（自动将副 PPU 线程、非音频 SPURS Job 与着色器编译线程分流到 Core 3，降低密集场景卡顿）；普通 3 核模式下则自动安全回退。

> [!NOTE]
> **版本更新**：日后更新移植版时，只需覆盖替换 TF 卡上的 `boku3_nx.nro` 即可，无需重新提取 `USRDIR/` 与 `EBOOT.ELF`，`gamedata/` 内的游戏存档也会完整保留。

---

## 按键映射

按键默认按 Switch 常规位置习惯映射，**`A` 为确认（PS3 ○）**、**`B` 为返回/取消（PS3 ×）**：

<div align="center">

| Switch 按键 | PS3 手柄映射 |
| --- | --- |
| A | ○（确认） |
| B | ×（返回 / 取消） |
| X | △ |
| Y | □ |
| R / L | R1 / L1 |
| ZR / ZL | R2 / L2 |
| 左摇杆按下 / 右摇杆按下 | L3 / R3（同时按下 **L3 + R3** 可切换右上角帧率显示） |
| + | START |
| − | SELECT |
| 左·右摇杆 / 十字键 | 左·右摇杆 / 十字键 |

</div>

---

## 分辨率与画质

游戏在掌机与底座模式下均输出标准 `1280×720` 画面，内部启用了针对 Tegra X1 GPU 实机负载优化的**四挡动态分辨率渲染**，并搭配 **5-tap AMD CAS 对比度自适应锐化放大**：

<div align="center">

| 挡位 | 内部分辨率 | 缩放比例 | 适用场景 |
| --- | --- | --- | --- |
| Tier 0 | `1280 × 720` | 100% | 室内、UI、过场与轻负载室外场景 |
| Tier 1 | `1120 × 630` | 87.5% | 中等复杂度室外草地/树林场景 |
| Tier 2 | `960 × 540` | 75% | 较重植被、同屏角色与远景场景 |
| Tier 3 | `800 × 450` | 62.5% | 极重负载场景兜底，优先保证帧率稳定 |

</div>

- **智能防抖升/降档**：通过 GPU Fence 耗时与帧时间 EMA 实时监测负载，重负载掉帧时快速降档稳帧，负载下降后按稳态窗口阶梯升回高分辨率；内置冷却期与升档失败惩罚表，避免同一场景频繁来回切换闪烁。
- **降分辨率接缝根治**：针对本作背景图块采用的虚拟像素边界特性，在降分辨率挡位自动注入 `-0.40625` 物理像素的子像素视口偏置，彻底消除 `630p` / `540p` / `450p` 下常见的横竖黑线与接缝线。
- **可开关帧率显示**：屏幕右上角默认显示实时 `FPS` 数值提示。游玩过程中随时**同时按下左右摇杆（`L3 + R3`）**即可开启/关闭帧率显示，设置会自动保存到 `/switch/boku3-nx/boku3_nx.cfg`（`show_fps=1` / `show_fps=0`），下次启动继续生效。

---

## 性能表现与默认频率

本移植版针对 **Switch 官方出厂默认频率** 开发与调优，**严格遵守零自动超频原则**（源码与发布版 NRO 中均无任何 `clkrst`、`pcv` 或主动调用 `appletSetCpuBoostMode` 的超频行为）：

- **目标帧率**：默认频率下即可在绝大部分场景稳定 **30 FPS**（含片头过场、角色交互与地图探索）。使用启用第 4 核心的 Forwarder 启动时，还能将 SPURS JobList 与后台线程分流至 Core 3，进一步缓解多角色/户外复杂场景下的 CPU 抢占掉帧。
- **着色器零卡顿优化**：内置基于 `glslang -> SPIRV-Cross -> uam` 的离线/在线 RSX 着色器翻译链，且 NRO 的 RomFS 中已**预打包 270 个常用 `.dksh` 编译缓存**，开箱即用，大幅消除首次入图或切场景时的编译卡顿。
- **长时待机与多场景切换稳定性**：已彻底排查并修复动态分辨率重分配引发的深度/颜色快照悬空句柄与 `Z24S8` 跨引擎拷贝问题，主菜单连续待机观看多轮录像与场景切换可稳定运行。

<div align="center">

| 运行模式 | CPU | GPU | 内存 |
| --- | --- | --- | --- |
| 掌机模式（默认） | 1020 MHz | 307.2 MHz | 1331.2 MHz |
| 底座模式（默认） | 1020 MHz | 768 MHz | 1600 MHz |

</div>

> [!CAUTION]
> 如果您选择使用 sys-clk、Horizon OC 等第三方超频插件手动拉高频率，请注意超频超出主机出厂设计规格，可能带来发热增加、续航下降或不稳定风险（尤其是内存超频存在损坏 NAND / TF 卡数据的隐患），请自行斟酌并做好备份。

---

## 技术原理

- **代码静态重编译，而非模拟器运行**：使用 `ps3recomp` 将 PS3 `EBOOT.ELF` 中的 PowerPC（PPU）指令离线静态重编译为 C++ 源码，同时将游戏内的 **SPU Job** 离线提升为原生 AArch64 C 代码（启用 `-O3`、`SPU_FLOAT_FAST`、`SPU_LS_DIRECT_STORE`、`SPU_INLINE_CHANNELS`），直接以原生 ARM64 指令在 Switch CPU 上运行。
- **Switch 原生 `deko3d` 渲染后端**：定制的 RSX 执行引擎与 `deko3d` 后端具备 `192 MiB` 持久静态 VBO/IBO 显存缓存、Pipeline/RenderTarget/纹理描述符状态去重、紧致顶点流上传通道以及降分辨率子像素对齐修正。
- **4 GiB 虚拟地址空间与协作式纤程**：利用 Switch `virtmem` 直接映射 PS3 的 4 GiB 虚拟地址空间（`guest_arena_nx.c`），并通过定制的 ARM64 汇编上下文切换纤程（`boku3_fiber_asm.S` / `boku3_fiber_nx.cpp`）实现低开销 PPU 线程调度。
- **原生系统功能与静态媒体解码**：接入 Switch 原生存档弹窗/软键盘封装（`nx_sysutil_ui.cpp`）及静态链接的精简版 FFmpeg（`libavcodec` / `libavutil`），在底层实现片头动画与音视频解码。

---

## 从源码编译

需要提前配置好 [devkitPro](https://devkitpro.org)（`devkitA64`、`libnx`、`deko3d`、`elf2nro`、`nacptool`）、CMake（`>= 3.20`）、Ninja、Python 3，以及外部依赖 `SPIRV-Cross` 和 `uam`（通过 `-DDANTE_THIRDPARTY_DIR=...` 指定路径）。

<div align="center">

| 目录 | 说明 |
| --- | --- |
| `src/` | Switch 主入口、`deko3d` 图形后端、着色器实时编译器、纤程、系统 UI 与崩溃日志 |
| `work/` | 离线重编译生成的 PPU/SPU 源码、SPU 提升工程及数据提取辅助脚本 |
| `third_party/` | `ps3recomp` 运行时与 HLE 系统库、`glslang`、`FFmpeg` |
| `cmake/` | devkitA64 工具链配置 |
| `scripts/` | 打包辅助脚本（NACP UTF-8 修正等） |

</div>

```powershell
# 配置工程（请将 DANTE_THIRDPARTY_DIR 指向包含 SPIRV-Cross 与 uam 的目录）
cmake -B build_nx -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE=cmake/switch-devkitA64.cmake `
  -DDANTE_THIRDPARTY_DIR="你的/thirdparty目录"

# 编译并打包包含 RomFS 着色器缓存的 NRO
cmake --build build_nx --target boku3_nx_nro -j 8
```

---

## 致谢

- **Millennium Kitchen / Sony Interactive Entertainment** — 《我的暑假3（ぼくのなつやすみ3）》原版游戏创作者。本项目为非官方粉丝自制移植，与官方无任何关联。
- **ps3recomp** — 静态重编译框架与 PS3 PPU/SPU/RSX HLE 运行时基础设施。
- **[devkitPro](https://devkitpro.org) & [switchbrew](https://github.com/switchbrew/libnx)** — `devkitA64` 工具链、`libnx` 与原生 `deko3d` 图形库。
- **KhronosGroup / [glslang](https://github.com/KhronosGroup/glslang)、[SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross) & [uam](https://github.com/devkitPro/uam)** — 着色器翻译与 Maxwell 编译工具链。
- **[FFmpeg](https://ffmpeg.org/)** — 音视频解码支持。

---

## 作者与关注

移植适配、性能优化与发布：**[访问作者 B 站主页](https://space.bilibili.com/479464750?spm_id_from=333.1007.0.0)**

---

## 免责声明

本项目为免费、开源的社区技术移植作品，**严禁任何形式的倒卖、捆绑游戏资源打包贩售或收费代装行为**；如果您是付费购买或付费代装获得本程序，说明您已被骗。

“ぼくのなつやすみ / 我的暑假”相关商标与版权归原版权方所有。本仓库不包含原版游戏的任何代码、贴图、模型、音频或程序镜像文件，玩家必须使用自己合法拥有的正版游戏文件提取配合运行。在 Nintendo Switch 上运行自制软件需要破解/自制系统环境，由此产生的账号封禁或主机风险由使用者自行承担。
