# at top of utils.py, add/import if not present
import importlib

def import_class(name: str):
    """
    Import a class or attribute specified by a dotted path string.
    Example:
      'graph.distance_weighted.AdjMatrixGraph' -> returns AdjMatrixGraph class
      'model.gcn_devLSTM.Model' -> returns Model class
    This implementation uses importlib.import_module for robust imports.
    """
    components = name.split('.')
    if len(components) == 1:
        # single name: just import module
        return importlib.import_module(name)
    # module path is everything except last component (the classname/attribute)
    module_path = '.'.join(components[:-1])
    attr_name = components[-1]
    mod = importlib.import_module(module_path)
    try:
        return getattr(mod, attr_name)
    except AttributeError as e:
        raise ImportError(f"Module '{module_path}' does not have attribute '{attr_name}': {e}")



def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)