from flax import traverse_util
import jax.numpy as jnp

def apply_positive_constraints(params):
    # Wir flatten den Parametertree zu einem Dictionary mit Pfaden
    flat = traverse_util.flatten_dict(params, sep='/')
    constrained = {}
    for key, value in flat.items():
        # key ist z. B. "Dense_0/kernel", "MyBlock/Dense_1/kernel_p", etc.
        # Wir prüfen, ob der letzte Teil des keys zu unseren Namen passt
        last = key.split('/')[-1]
        if last in {'kernel_z', 'kernel_y', 'kernel_p', 'kernel_f', 'kernel_w_growth', 'kernel_w_eta_p'}:
            constrained[key] = jnp.maximum(value, 0.)
        else:
            constrained[key] = value
    # Wir bauen den Tree wieder zusammen
    return traverse_util.unflatten_dict(constrained, sep='/')