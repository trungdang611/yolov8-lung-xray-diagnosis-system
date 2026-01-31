# Vindr_Chest_X-ray_AI

## Tạo môi trường đặt tên là teton trong thư mục chưa source

```
sudo apt-get update

sudo apt autoremove

cd ~

mkdir train

git clone https://github.com/ultralytics/yolov5

cd yolov5

apt install python3.10-venv -y

python3 -m venv conda

```

## Kích hoạt môi trường ảo venv vừa tạo

```
source /root/train/yolov5/conda/bin/active
```

## Cài dặt các thư viện trong thư mục requirements.txt

```
pip install -r requirements.txt
```

Chỉnh nc = 14 trong thư mục models/yolov5m.yaml

chỉnh lr0=0.001 lrf=0.0001 trong thư mục data/hyp/hyp.scratch-med.yaml

```

code chạy với 2 GPU
python -m torch.distributed.run --nproc_per_node 2 train.py --img 640 --batch 16 --epochs 200 --cache --data models/data.yaml --weights yolov5s.pt --hyp hyp.scratch-med.yaml --optimizer SGD --device 0,1
```

```

code chạy với 1 GPU
python train.py --img 1024 --batch 16 --epochs 50 --cache --data models/data.yaml --weights yolov5s.pt
```

!yolo task=detect mode=train model=yolov8s.pt data=data/data.yaml epochs=200 imgsz=640 lr0=0.001 lrf=0.01 cache=True