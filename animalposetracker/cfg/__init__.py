from pathlib import Path

FILE_DIR = Path(__file__).resolve()
CFG_DIR = FILE_DIR.parent
DATA_DIR = CFG_DIR / 'datasets'
MODEL_DIR = CFG_DIR /'models'
DEFAULTS_DIR = CFG_DIR / 'defaults'
#: The two default files mirror the two project configuration files: one for the model side,
#: one for the analysis side.
ENGINE_CFG_PATH = DEFAULTS_DIR / 'engine.yaml'
ANALYSIS_CFG_PATH = DEFAULTS_DIR / 'analysis.yaml'
TRAINING_CFG_PATH = ENGINE_CFG_PATH

MODEL_YAML_PATHS = {
    'AnimalRTPose': MODEL_DIR / 'animalrtpose.yaml',
    'AnimalViTPose': MODEL_DIR / 'animalvitpose.yaml',
}
DATA_YAML_PATHS = {
    'AcinoSet': DATA_DIR / 'acinoset.yaml',
    'AnimalKingdom': DATA_DIR / 'animalkingdom.yaml',
    'AnimalPose': DATA_DIR / 'animalpose.yaml',
    'AnimalPoseFly': DATA_DIR / 'aniposefly.yaml',
    'AnimalPoseMouse': DATA_DIR / 'aniposemouse.yaml',
    'AP10K': DATA_DIR / 'ap10k.yaml',
    'APT36K': DATA_DIR / 'apt36k.yaml',
    'APTv2': DATA_DIR / 'aptv2.yaml',
    'ATRW': DATA_DIR / 'atrw.yaml',
    'AWA': DATA_DIR / 'awa.yaml',
    'COCO-Pose': DATA_DIR / 'coco-pose.yaml',
    'Fish': DATA_DIR / 'fish.yaml',
    'Fly': DATA_DIR / 'fly.yaml',
    'Horse10': DATA_DIR / 'horse10.yaml',
    'locust': DATA_DIR / 'locust.yaml',
    'LoTE-Web': DATA_DIR / 'lote_web.yaml',
    'LOTE-Wild': DATA_DIR / 'lote_wild.yaml',
    'LSP': DATA_DIR / 'lsp.yaml',
    'Macaque': DATA_DIR /'macaque.yaml',
    'Marmoset': DATA_DIR /'marmoset.yaml',
    'Tri-Mouse': DATA_DIR /'trimouse.yaml',
    'OpenMonkeyChallenge': DATA_DIR / 'openmonkeychallenge.yaml',
    'Pups': DATA_DIR / 'pups.yaml',
    'Quadruped-80K': DATA_DIR / 'quadruped.yaml',
    'StanfordExtra': DATA_DIR /'stanfordextra.yaml',
    'TopViewMouse': DATA_DIR / 'topviewmouse.yaml',
    'Zebra': DATA_DIR / 'zebra.yaml',
}


def training_defaults_tree():
    """The ``train`` section of ``cfg/defaults/engine.yaml``."""
    import yaml

    with ENGINE_CFG_PATH.open("r", encoding="utf-8") as stream:
        return (yaml.safe_load(stream) or {}).get("train", {})
