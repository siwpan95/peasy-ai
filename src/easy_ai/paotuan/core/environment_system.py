"""已迁至 ``easy_ai.packs.trpg.paotuan.core.environment_system``；此处保留旧路径别名（P8 收口）。

别名不做转发包装，直接复制同一批对象，因此 ``is`` 判断与 pickle 的旧路径
（``G:/repos/peasy-ai/src/easy_ai/paotuan/core/environment_system.py``）都能继续解析；新代码请 import ``easy_ai.packs.trpg.paotuan.core.environment_system``。
"""
import importlib as _importlib

_impl = _importlib.import_module("easy_ai.packs.trpg.paotuan.core.environment_system")
globals().update({_name: _value for _name, _value in vars(_impl).items() if not _name.startswith("__")})
