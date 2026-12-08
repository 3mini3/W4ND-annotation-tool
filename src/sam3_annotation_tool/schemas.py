from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import uuid

class PromptItem(BaseModel):
    """One text prompt and the class its masks are labeled with."""
    prompt: str
    class_name: str = ""  # Empty = use the prompt as the class name

    @property
    def label(self) -> str:
        return self.class_name or self.prompt

class PointClick(BaseModel):
    """A click on the input image."""
    x: int
    y: int
    label: int = 1  # 1=Include, 0=Exclude
    class_name: str = ""

class SelectorInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    image: Any  # PIL Image
    text: Optional[str] = None
    class_name_override: Optional[str] = None
    input_boxes: List[List[int]] = []  # [[x1, y1, x2, y2], ...]
    input_labels: List[int] = []       # [1, 0, ...] 1=Include, 0=Exclude
    crop_box: Optional[List[int]] = None # [x1, y1, x2, y2]
    prompts: List[PromptItem] = []     # Preset: run each of these instead of `text`

class ObjectState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    object_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    score: float
    number: int = 0 # Serial number shown in the editor (per image)

    # To make mutable in the future
    class_name: str
    anchor_box: List[int] # [x1, y1, x2, y2] - STATIC from Selector
 
    # Numpy array - DYNAMIC (Selector -> Refiner)
    binary_mask: Any
    
    # Backup for Undo (Selector result)
    initial_mask: Any = None
    
    # Refinement History
    input_points: List[List[int]] = []
    input_labels: List[int] = []

class ClickRecord(BaseModel):
    """One refinement click in the editor."""
    obj_id: str                # Mask the click refined
    point: List[int]           # [x, y]
    label: int                 # 1=Include, 0=Exclude
    selected: List[str] = []   # Masks selected when the click was made
    auto: bool = False         # Added by Refine Masks (center point), not by a click

class GlobalStore(BaseModel):
    image_path: Optional[str] = None
    objects: Dict[str, ObjectState] = {}
    deleted: Dict[str, ObjectState] = {} # Removed in the editor, can be restored
    clicks: List[ClickRecord] = [] # Refinement clicks in order; the source of each mask's points
    refined: bool = False # Refine Masks was applied and no mask changed shape since
    merges: List[Dict[str, Any]] = [] # Merges on this image, newest last, for undo (not saved)

class ProjectState(BaseModel):
    playlist: List[str] = []
    current_index: int = -1
    annotations: Dict[str, GlobalStore] = {}
    prompt_history: List[str] = []
    class_name_history: List[str] = []
    label_map: Dict[str, str] = {} # class_name -> label used on export
