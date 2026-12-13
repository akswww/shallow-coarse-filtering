import os

METHODS = ("gemfilter", "twostage", "fastkv", "snapkv", "h2o")


def model_tag(model_id):
    tag = os.path.basename(model_id.rstrip("/")).lower()
    return tag[len("meta-"):] if tag.startswith("meta-") else tag


def run_name(model, method="fullkv", *, sel=None, topk=None, ratio=1.65, coarse=None,
             block=1, pool=0, schedule=None, tsp=None, tsp_rate=None, retain_rate=None,
             heads="all", tmpl=False, qwin=32, snap=False, swap=0):
    name = model if method == "fullkv" else f"{model}-{method}"
    if sel is not None:
        name += f"-layer-{sel}"
    if topk is not None:
        name += f"-{topk}"
    if method == "twostage":
        name += f"-r{ratio:g}-f{coarse}" + (f"-b{block}" if int(block) > 1 else "")
        if int(pool):
            name += f"-p{pool}"
        if schedule:
            name += f"-sched{schedule}"
    elif method == "fastkv":
        name += f"-tsp{tsp}-t{tsp_rate:g}-propprop-rr{retain_rate:g}"
        if coarse is not None:
            name += (f"-f{coarse}-sched{schedule}" if schedule
                     else f"-f{coarse}-r{ratio:g}-b{block}")
            if int(pool) and not schedule:
                name += f"-p{pool}"
    if coarse is not None and heads != "all":
        name += f"-{heads}"
    if coarse is not None and int(qwin) != 16:
        name += f"-w{int(qwin)}"
    if coarse is not None and int(swap):
        name += f"-swap{int(swap)}"
    if coarse is not None and snap:
        name += "-ws"
    if tmpl:
        name += "-tmpl"
    return name
