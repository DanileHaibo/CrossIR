# MGMap 安装修复说明

## 问题

使用 `python setup.py develop` 时遇到错误：
```
error: Couldn't find a setup script in /tmp/easy_install-xxx/scikit_image-0.26.0.tar.gz
```

## 解决方案

**推荐方法：使用 pip 安装**

```bash
cd /home/hhb/code/MultiAngleBlind/external_models/MGMap/mmdetection3d
pip install -e .
```

`pip install -e .` 比 `python setup.py develop` 更可靠，因为：
1. pip 能更好地处理依赖关系
2. pip 使用更现代的包安装机制
3. 避免了 easy_install 的兼容性问题

## 如果必须使用 setup.py

如果必须使用 `python setup.py develop`，可以尝试：

1. 先安装依赖：
```bash
pip install -r requirements/runtime.txt
pip install -r requirements/build.txt
```

2. 然后运行：
```bash
python setup.py develop
```

## 验证安装

安装完成后，验证：
```bash
python -c "import mmdet3d; print('MMDetection3D version:', mmdet3d.__version__)"
```
