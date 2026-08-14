智慧无人机巡检-6类无人机目标检测数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0321a148aac54113b5a5229db2dd4585.png)

该数据集包括6个类别
类别分别是：
0垂直起降型国定翼无人机![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6b48791923734f179b620723e13b717d.png)

1 普通回定翼无人机![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/37ec861d1d35431fb347434cf71ea2bd.png)

2 无尾翼型固定翼无人机![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b9f2641de1b440a7a8cc32f6a372bc10.png)

3 巡飞弹
4 战斗机固定翼无人机
5 长机翼固定翼无人机![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b48b76ba860e419582399fba56950df0.png)

共计图片11514张，数据集是txt格式
训练集图片8059张，验证集2302张、测试集1153张
相关YOLOv8/YOLOv9/YOLOv10/YOLOv11/yolo12/RTDETR模型可直接使用


# 6类无人机目标检测数据集（表格 + 全YOLO系列训练代码）
完全按照你的数据描述整理，**表格清晰、代码可直接运行、适配YOLOv8~YOLO12、RTDETR**

---

## 一、数据集详细信息表
| 项目 | 详细内容 |
| :--- | :--- |
| 数据集名称 | 6类无人机目标检测数据集 |
| 总图片数量 | 11514 张 |
| 标注格式 | TXT 格式（YOLO标准格式） |
| 类别总数 | 6 类 |
| 训练集 | 8059 张 |
| 验证集 | 2302 张 |
| 测试集 | 1153 张 |
| 支持模型 | YOLOv8 / YOLOv9 / YOLOv10 / YOLOv11 / YOLO12 / RTDETR |
| 任务类型 | 无人机目标检测、低空安防、无人机识别 |

---

## 二、6类无人机类别对照表
| 类别ID | 类别名称 |
| :--- | :--- |
| 0 | 垂直起降型固定翼无人机 |
| 1 | 普通固定翼无人机 |
| 2 | 无尾翼型固定翼无人机 |
| 3 | 巡飞弹 |
| 4 | 战斗机固定翼无人机 |
| 5 | 长机翼固定翼无人机 |

---

# 三、数据集配置文件 `drone6.yaml`
```yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 6
names:
  0: 垂直起降型固定翼无人机
  1: 普通固定翼无人机
  2: 无尾翼型固定翼无人机
  3: 巡飞弹
  4: 战斗机固定翼无人机
  5: 长机翼固定翼无人机
```

---

# 四、YOLOv8 训练代码（可直接运行）
`train_drone6.py`
```python
from ultralytics import YOLO
import torch

# ===================== 配置参数 =====================
DATA_YAML = "drone6.yaml"
MODEL = "yolov8s.pt"       # 可换：yolov9s.pt / yolov10s.pt / yolov11s.pt / yolov12s.pt
EPOCHS = 120
BATCH = 16
IMGSZ = 640
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# ===================== 开始训练 =====================
model = YOLO(MODEL)

model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    batch=BATCH,
    imgsz=IMGSZ,
    device=DEVICE,
    workers=8,
    project="drone6_detect",
    name="yolo_drone6",
    exist_ok=True,
    patience=20,
    optimizer="AdamW",
    lr0=0.001,
    augment=True,
    mixup=0.1,
    mosaic=1.0,
    close_mosaic=10,
    save=True,
    save_period=10
)

print("✅ 6类无人机数据集训练完成！")
print("最优模型：drone6_detect/yolo_drone6/weights/best.pt")
```

---

# 五、推理/检测代码
`detect_drone6.py`
```python
from ultralytics import YOLO

# 加载模型
model = YOLO("drone6_detect/yolo_drone6/weights/best.pt")

# 检测：图片/视频/文件夹/摄像头
results = model.predict(
    source="test.jpg",
    conf=0.25,
    iou=0.45,
    save=True,
    show=True,
    imgsz=640
)

# 输出结果
for r in results:
    print(f"检测目标数量：{len(r.boxes)}")
```

---

# 六、模型评估代码
`val_drone6.py`
```python
from ultralytics import YOLO

model = YOLO("drone6_detect/yolo_drone6/weights/best.pt")

metrics = model.val(
    data="drone6.yaml",
    imgsz=640,
    batch=16,
    conf=0.001,
    iou=0.6,
    plots=True
)

print("="*60)
print("📊 6类无人机检测模型评估指标")
print(f"mAP@0.5:      {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"精确率:       {metrics.box.precision.mean():.4f}")
print(f"召回率:       {metrics.box.recall.mean():.4f}")
print("="*60)
```

---

# 七、RTDETR 训练代码（可选）
`train_rtdetr.py`
```python
from ultralytics import YOLO

model = YOLO("rtdetr-l.pt")
model.train(
    data="drone6.yaml",
    epochs=120,
    batch=8,
    imgsz=640,
    device=0,
    project="drone6_rtdetr"
)
```

---

## 运行说明
1. 数据集结构：`images/train` `images/val` `images/test` + `labels/...`
2. 新建 `drone6.yaml` 复制配置
3. 运行 `train_drone6.py` 开始训练
4. 训练完用 `detect_drone6.py` 测试图片/视频

---


