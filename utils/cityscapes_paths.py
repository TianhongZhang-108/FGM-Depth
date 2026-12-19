from pathlib import Path


_CANONICAL_DIRS = {
    'leftImg8bit': ['leftImg8bit', 'leftImg8bit_trainvaltest/leftImg8bit'],
    'camera': ['camera', 'camera_trainvaltest/camera'],
    'disparity': ['disparity', 'disparity_trainvaltest/disparity'],
    'gtFine': ['gtFine', 'gtFine_trainvaltest/gtFine'],
}


def find_cityscapes_dir(root, name):
    root = Path(root)
    candidates = _CANONICAL_DIRS.get(name, [name])
    for rel in candidates:
        path = root / rel
        if path.is_dir():
            return path
    return root / candidates[0]


def cityscapes_roots(root):
    return {name: find_cityscapes_dir(root, name) for name in _CANONICAL_DIRS}
