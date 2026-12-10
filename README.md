# ThetaForge

ThetaForge วัดว่า Theta-200M รักษาความสามารถของ CNN หลัง Encode/Decode ได้แค่ไหน และทดสอบว่าการค้นหาใน latent space ให้น้ำหนักโมเดลที่ดีกว่าการค้นหาใน weight space ภายใต้งบเวลาเดียวกันหรือไม่

## โครงโปรเจกต์

```text
ThetaForge/
├── core/          encoder.py, decoder.py, latent_space.py
├── evolution/     mutation.py, crossover.py, selection.py, population.py
├── optimizers/    latent_adam.py, hybrid_optimizer.py
├── agents/        architect.py, evaluator.py
├── benchmarks/    mnist.py, cifar10.py, transformer.py
├── dashboard/     index.html
├── experiments/   run.py
└── train.py
```

`train.py` เรียก experiment runner ซึ่งใช้ architect สร้างและฝึก parent models และใช้ evaluator วัด validation และ test metrics ส่วน `.agents/` เก็บบทบาท Codex และ `thetaforge/` รองรับคำสั่งและ imports เดิม

## เริ่มรัน

ใช้ Python 3.10 ขึ้นไป ครั้งแรกต้องดาวน์โหลดชุดข้อมูลและ checkpoint ของ Theta-200M โปรแกรมเลือก CUDA เมื่อ PyTorch ตรวจพบ GPU สามารถใช้ `--device cpu` หรือโหลด pipeline ที่บันทึกไว้ด้วย `--theta-path /path/to/pipeline` ได้

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

วัดผลก่อนและหลัง Encode/Decode แล้วบันทึก JSON และน้ำหนักของโมเดลที่สร้างคืนได้ดีที่สุดตาม validation loss

```bash
python train.py --output-dir runs/reconstruction-2001
```

ลอง crossover และ mutation โดยให้ทั้งสองวิธีประเมินลูกจำนวนเท่ากัน

```bash
thetaforge --generations 3 --children 4 --output-dir runs/evolution-2001
```

เพิ่ม Hybrid Optimizer และ AdamW baseline โดยกำหนดงบเวลาเท่ากันให้ทั้งสี่วิธี

```bash
python train.py --search-seconds 120 --hybrid-steps 2 --output-dir runs/hybrid-2001
```

ใช้ `--benchmark mnist` สำหรับ SmallCNN บน MNIST หรือ `--benchmark transformer` สำหรับ Vision Transformer สองบล็อกบน CIFAR-10 ใช้ `--seed` ทดลองซ้ำและ `--theta-revision` ตรึง checkpoint revision รายละเอียดพารามิเตอร์อยู่ใน `python train.py --help` [Theta ViT quickstart](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/quickstart.ipynb)

## วิธีทดลอง

- **ชุดข้อมูล** ใช้ 45,000 ภาพสำหรับ train บน CIFAR-10 หรือ 55,000 ภาพบน MNIST ทั้งสองชุดแยก 5,000 ภาพจาก train split สำหรับ validation และใช้ test split ทางการ 10,000 ภาพหลังคัดเลือกเสร็จ
- **โมเดลตั้งต้น** ฝึก SmallCNN ด้วย Adam แล้วแยกเป็น parent สองตัวจาก checkpoint เดียวกัน แต่ละตัวฝึกต่อด้วยลำดับข้อมูลต่างกัน การใช้จุดเริ่มร่วมกันช่วยให้การผสม filters ที่ตำแหน่งเดียวกันมีความหมาย ตัวโมเดลใช้ชื่อและขนาดพารามิเตอร์ตามตัวอย่างของ Weight Space Labs. [Theta training notebook](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/train.ipynb)
- **Reconstruction** เปรียบเทียบน้ำหนักเดิมกับน้ำหนักที่ Decode จาก Theta-200M โดยรายงาน accuracy, loss และ relative L2 ของ weights. [Theta-200M checkpoint](https://huggingface.co/weightspacelabs/theta-200M)
- **Evolution** ทุกวิธีเริ่มจากโมเดลสองตัวที่ Decode แล้ว วิธีวิวัฒนาการใช้ interpolation ตาม `--alpha` เติม Gaussian noise ในพิกัดที่สุ่มตาม `--mutation-rate` โดยใช้ส่วนเบี่ยงเบนมาตรฐานเท่ากับ `--mutation-scale` คูณ RMS ของ tensor แล้วเก็บสองตัวที่มี validation cross-entropy ต่ำสุด
- **Hybrid** ปรับ latent ของลูกด้วย AdamW ผ่าน decoder ที่ตรึงพารามิเตอร์ไว้ โดยคำนวณ gradient จาก train split ส่วน AdamW baseline ปรับ weights ของ parent ทั้งสองด้วยลำดับ minibatch เดียวกัน และประเมินสลับทีละโมเดลหลังครบ `--hybrid-steps` ใช้ `--latent-lr` และ `--weights-lr` ปรับ learning rate ของแต่ละวิธี
- **งบค้นหา** `--generations` จับคู่จำนวนการประเมิน ส่วน `--search-seconds` รวมเวลาสร้างลูก ปรับพารามิเตอร์ Decode และ validation ลูกที่ประเมินเสร็จเลยกำหนดไม่มีสิทธิ์ชนะ รายงานแยกจำนวนที่เริ่ม จำนวนที่เสร็จทัน จำนวน AdamW steps และเวลาจริง เวลาฝึกและ Encode/Decode โมเดลตั้งต้นบันทึกแยกไว้

`report.json` เก็บผลก่อนและหลัง Decode ของแต่ละ parent, ผลผู้ชนะ, seed, เวอร์ชันแพ็กเกจ และเวลา Accuracy ใน JSON อยู่ในช่วง 0–1 ส่วน `test_accuracy_delta_pp` มีหน่วยเป็นจุดเปอร์เซ็นต์ ใช้ `build_model()` จาก benchmark ในรายงานเพื่อสร้างโมเดล แล้วโหลด `.safetensors` ผ่าน `load_state_dict`

เปิด [dashboard/index.html](dashboard/index.html) ในเบราว์เซอร์เพื่อเลือกไฟล์ `report.json` ดูผลของแต่ละวิธี หรือปรับ Parent A และ Mutation Rate ในกราฟจำลอง latent

## ทำงานต่อใน Codex

อ่าน [AGENTS.md](AGENTS.md) สำหรับกติกาการทำงาน [MEMORY.md](MEMORY.md) สำหรับการตัดสินใจและสถานะล่าสุด และ [บทบาทเอเจนต์](.agents/README.md) สำหรับงานวิจัย งานพัฒนา และงานตรวจผล

ชุดทดสอบออฟไลน์ใช้ PyTorch กับข้อมูลจำลองเพื่อตรวจการคัดเลือกและการจับงบเวลา ใช้คำสั่ง CIFAR-10 ข้างต้นเพื่อวัดผลของ checkpoint จริง

```bash
python -m unittest discover -s tests
```
