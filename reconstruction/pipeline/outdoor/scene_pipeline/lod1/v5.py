"""Bind V5 module-level I/O to one scene without mutating shared module globals."""

from types import FunctionType, SimpleNamespace

from coreio import require


def clone(module, **deps):
    """Rebind functions defined by the module, preserving their defaults and closures."""
    table = vars(module).copy()
    for name, fn in list(table.items()):
        if isinstance(fn, FunctionType) and fn.__module__ == module.__name__:
            copy = FunctionType(fn.__code__, table, fn.__name__, fn.__defaults__, fn.__closure__)
            copy.__kwdefaults__ = fn.__kwdefaults__
            table[name] = copy
    table.update(deps)
    return SimpleNamespace(**{k: v for k, v in table.items() if not k.startswith("__")})


def bind(scene, folder, *, arrays, objects, modules):
    def bound(key, value):
        require(scene.key == key, "scene not bound")
        return value

    def local(key):
        return bound(key, folder)

    def inputs(key):
        return tuple(arrays(local(key) / (name + ".npz")) for name in ("grid", "plane", "land"))

    deps = dict(
        rect=lambda key: bound(key, scene.bounds),
        folder=local,
        baseline=local,
        target=local,
        work=lambda key: bound(key, scene.work),
        geo=scene.geo,
        inputs=inputs,
        dets=scene.dets,
        sites=(scene.key,),
    )
    ob = clone(objects, **deps)
    deps["data"] = ob.data
    return SimpleNamespace(ob=ob, **{m.__name__: clone(m, **deps) for m in modules})
