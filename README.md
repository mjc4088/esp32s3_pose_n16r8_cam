# ESP32-S3-N16R8-CAM 姿态推理

这个独立的 PlatformIO 工程使用 ESP32-S3 双核、16 MB Flash 和 8 MB 八线 PSRAM。默认模型是 FourierShuffleNet，匹配权重 `zf_FourierShuffleNet-0.29+0.17.pth`。原 ESP32 工程和各个导出目录无需改动。

## 第一次运行

1. 使用开发板上标有 UART 的 Type-C 接口，关闭占用串口的串口助手。用 VS Code 的 PlatformIO 打开本目录，选择环境 `s3cam`，选择实际端口后 Upload。默认没有锁定 COM4。首次写入会更换芯片上的程序和分区表，请先备份要保留的数据。
2. 打开串口助手，设置 115200、8N1，按一下 EN 或 RESET。启动信息应有 `ESP32-S3`、`Flash=16777216`、非零的 `PSRAM`、`model=FourierShuffleNet`、`source=Flash` 和 `Ready`。如果 PSRAM 未被识别，检查模组型号和 `qio_opi` 设置。
3. 发送 ASCII 文本 `TEST`，可选 CRLF。它使用内置的 224×224 样本 Y0P0，不需要插卡或连接摄像头。默认模型的电脑端参考结果是 `yaw=0 pitch=0`。等待返回完整结果后再发送下一条。
4. 发送 `CAM` 拍一帧并推理。首次调用才会启动摄像头。摄像头初始化失败时仍可使用 TEST 和文件输入。普通摄像头画面可能与训练用的卫星偏振图像差别很大，预测角度需要用有标签的实拍数据验证。

## 输入与计时

| 发送内容 | 行为 |
| --- | --- |
| `INFO` | 显示 CPU 频率、Flash、PSRAM、模型、权重来源与工作区大小 |
| `TEST` | 使用内置样本。可连测 3 次，比较后两次的 elapsed_ms |
| `CAM` | OV3660，240×240 RGB565，转 224×224 RGB888。首次拍照时丢弃前几帧 |
| `a_dataset/yaw0.0_pitch0.0_roll0.0_HH.bmp` | 读取 TF 卡相对路径，文件须为 512×512 非压缩 24 位 BMP |
| `Y0P5.RGB` | 读取 TF 卡 224×224 RGB888 原始数据，文件长度 150528 字节 |
| 串口助手发送二进制 BMP 文件 | 直接接收原始文件字节，不能发送十六进制文本或额外的文件传输协议头 |

`elapsed_ms` 从输入准备完成到预测结束，包括归一化、模型读取、计算和结果提取，不含相机曝光、串口传图或读取输入图片的时间。115200 波特率下发送一张约 786 KB 的 BMP，光传输就需约 68 秒。测速优先使用 TEST 或 TF 路径。`conv_math_ms` 只统计由卷积工作线程计时的算子，`dual_tiles` 统计双核运行批次数。

## 在代码中按编号切换

打开 `src/model_config.h`，只改 `#define MODEL_ID 9` 这行的数字，保存后在 PlatformIO 里对 `s3cam` 执行 Upload。每次编译只装入一套网络。发送串口命令 `INFO` 可查看 `id`、`model` 和 `source`，再用 `TEST` 推理。串口不解析 `MODEL 1` 这类命令。切换 1 到 9 时不用运行 select_model.cmd。

例如选 1 时，编译日志显示 `MODEL 1 ConvNeXt_T (113489088 bytes) -> SD /models/MODEL1.BIN`。将卡插入开发板后，在串口看到 `id=1 model=ConvNeXt_T` 和 `source=SD /models/MODEL1.BIN`。首次推理时才打开模型文件。切到 9 后用内置样本或相机可拔卡运行，读取卡上的 BMP 仍需插卡。请在断电时插拔卡。

| MODEL_ID | 模型 | 权重字节数 | 使用位置 |
| ---: | --- | ---: | --- |
| 1 | ConvNeXt_T | 113,489,088 | SD `/models/MODEL1.BIN` |
| 2 | GhostNetV3 | 9,934,240 | Flash |
| 3 | RepVGG | 31,802,816 | SD `/models/MODEL3.BIN` |
| 4 | RepViT | 19,837,024 | SD `/models/MODEL4.BIN` |
| 5 | ShuffleNetV2 | 7,934,056 | Flash |
| 6 | StarNet_S1 | 11,233,568 | Flash |
| 7 | SwinTransformer | 132,759,336 | SD `/models/MODEL7.BIN` |
| 8 | ViT | 364,636,032 | SD `/models/MODEL8.BIN` |
| 9 | FourierShuffleNet | 6,314,536 | Flash，默认 |

- **电脑工程里的 models/** 必须保留，存有九份网络结构和四份小模型权重。PlatformIO 用 `tools/pio_model.py` 和 `tools/select_model.py` 自动生成 `src/selected.h` 和 `weights.bin`。不要手改这两个生成文件。工程编译无需挂载 SD 卡，也不依赖原始导出目录或 firmware 目录。
- **SD 卡上的 models/** 可保留全部九个 BIN。卡上不需要放头文件。支持 FAT32 和 exFAT，文件名沿用 `E:\models\MODEL1.BIN` 到 `MODEL9.BIN`，盘符变化不影响程序。大模型只读指定编号文件，缺失、长度不符或 CRC 校验失败时不输出预测结果。卡上存放的是导出的模型权重，不能用固件镜像代替。
- 内置上限为 13 MiB，给程序、样本和分区留出空间。小模型取自电脑工程，编译时写入固件，更新 SD 卡上的同名文件不会更改 Flash 权重。大模型只嵌入 4 字节占位数据和网络结构，推理时分块读取 SD 卡。旧压缩包中的固件没有编号切换功能。

## 导入其他训练权重

用 convert_pth.cmd 导出后，把包含 `layers.h` 和 `MODEL.BIN` 的 `*_esp32` 文件夹拖到 `select_model.cmd`。脚本校验后更新自定义编号 0 并自动将 MODEL_ID 改为 0，保留 1 到 9 的预设。重新编译上传。仅在自定义编号 0 的 SD 模式下，使用卡根目录的 `/MODEL.BIN`。可用 `select_model.cmd "导出目录" --sd` 强制自定义模型走 SD 卡。回到预设模型时把编号改回 1 到 9 再上传。

## 板卡与实现

- 使用 PlatformIO 的 ESP32-S3-DevKitC-1 基础定义，工程覆盖为 16 MB Flash、80 MHz QIO Flash、80 MHz OPI PSRAM、240 MHz CPU。单应用分区，不支持双固件 OTA。编译输出中基础板名称可能仍显示 N8。
- 商品照片没有引脚表。默认参考[同类双 Type-C 摄像头板的引脚表](https://docs.keyestudio.com/projects/MB0184/en/latest/docs/MB0184%20ESP32-S3%20CAM%20Development%20Board.html)，无法仅凭外观确认欣微所有批次的接线。引脚和翻转设置集中在 `src/board_pins.h`。板载 TF 使用单线 SD_MMC，CLK 39、CMD 38、D0 40，优先 20 MHz，挂载失败尝试 4 MHz。固件通过 SdFat 只读访问 TF 卡，不会自动格式化。首次读取卡上图片或权重时，串口会显示 `TF ready: FAT32` 或 `TF ready: exFAT`。更换卡后请重启开发板。默认相机 SDA 4、SCL 5、XCLK 15、PCLK 13、VSYNC 6、HREF 7，D0 至 D7 为 11、9、8、10、12、18、17、16。若实物资料不同请按厂家引脚表修改后重新编译。
- Flash 模式开机校验一次，推理时从映射的只读权重取数据。TF 模式每次顺序读取一遍权重并在返回角度前完成 CRC 校验。所有中间张量复用 PSRAM，不生成 TF 临时文件。大模型仍有明显的计算与读卡成本。
- 电脑端测试使用 `tools/verify.py`，依赖原工作区的模型导出目录、PyTorch 和 MinGW。默认比较两张样本的全部 720 个分类分数和两个角度，并检查单字节损坏的模型被拒绝。电脑端耗时不能作为实板速度。
