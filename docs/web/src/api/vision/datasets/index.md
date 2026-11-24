# paddle.vision.datasets

内置数据集(MNIST 家族 + Cifar10),构造时自动下载(含 MD5 校验)并缓存。

- [MNIST](mnist.html) ⚙ —— 手写数字(28×28 灰度,60k/10k)
- [FashionMNIST](fashion_mnist.html) ⚙ —— 衣物图片(继承 MNIST,仅换数据源)
- [Cifar10](cifar10.html) ⚙ —— 彩色小图(32×32 RGB,10 类)

## 用法

```lua
local vision = paddle.vision

local train = vision.datasets.MNIST{ mode = "train" }  -- 首次自动下载 + 校验
print(#train)                    -- 60000(mode="train" 时)
local img, label = train[1]      -- 1-based;label 也是 1-based
```

完整签名与其余参数见 [MNIST](mnist.html)(`image_path` / `label_path` 可指向
本地文件;`download` 可注入测试用的下载函数)。
