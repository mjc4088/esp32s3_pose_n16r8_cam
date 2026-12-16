#pragma once

// 只改下面这行的数字，保存后执行 PlatformIO Upload。每次烧录选一个模型。
#define MODEL_ID 2

// 1  ConvNeXt_T         SD /models/MODEL1.BIN
// 2  GhostNetV3         Flash
// 3  RepVGG             SD /models/MODEL3.BIN
// 4  RepViT             SD /models/MODEL4.BIN
// 5  ShuffleNetV2       Flash
// 6  StarNet_S1         Flash
// 7  SwinTransformer    SD /models/MODEL7.BIN
// 8  ViT                SD /models/MODEL8.BIN
// 9  FourierShuffleNet  Flash
// 0  自定义模型，使用 select_model.cmd 导入。自定义 SD 模型放在 /MODEL.BIN。

#if MODEL_ID < 0 || MODEL_ID > 9
#error "Select MODEL_ID 1 to 9, or import a custom model with select_model.cmd"
#endif

#define POSE_STR_IMPL(x) #x
#define POSE_STR(x) POSE_STR_IMPL(x)
#if MODEL_ID == 0
#define POSE_SD_PATH "/MODEL.BIN"
#else
#define POSE_SD_PATH "/models/MODEL" POSE_STR(MODEL_ID) ".BIN"
#endif
