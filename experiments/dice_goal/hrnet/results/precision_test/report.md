# 优化后 HRNet 测试集推理

使用 `hrnet_precision_e40/best.pt`（第 22 轮），对 `umud-dataset/test_images_v2/test_set_v2` 中 309 张 tif/png 图逐张推理。原图按既有 canonical 路径直接缩放至 512×512，灰度复制为三通道，sigmoid 概率 >0.5；无 TTA、融合或测试集调参。未使用标注。

该目录无对应真值标签，无法计算测试集 Dice、召回、精确率，也不能依据预测掩膜判断模型优劣；本次不是带真值的测试集性能评估。输出为肌束分割掩膜，不含 PA、FL、MT，不能直接视为竞赛提交文件。512 网格掩膜位于 masks512，逐图前景像素和原图尺寸见 per_image.csv。最近邻映射回原图的掩膜保存在服务器 `~/umud_mask2former/runs/hrnet_precision_test/masks_native/`；它只是网格坐标映射，并不增加原图空间细节。

服务器 RTX 4080 SUPER、Python 3.10、torch 2.4.1、timm 1.0.31、OMP 4；样本流式读取，309 图推理和输出约 21.77 秒，GPU 进程分配峰值 0.369 GiB，主进程 RSS 峰值 1.226 GiB（不含其他进程）。完整依赖、权重哈希和训练说明见上级 README。测试集没有参与模型选择或训练。
