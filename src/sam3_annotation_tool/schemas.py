from pydantic import BaseModel, Field, ConfigDict, PrivateAttr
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
    number: int = 0 # Serial ordering key, not a Nano Banana identity
    parent_id: Optional[int] = Field(default=None,ge=1,le=65535)
    part_index: Optional[int] = Field(default=None,ge=0,le=255)
    review_flags: List[str] = Field(default_factory=list)

    @property
    def display_id(self) -> str:
        if self.parent_id is None: return f"#{self.number}"
        if not self.part_index: return str(self.parent_id)
        return f"{self.parent_id}-{self.part_index}"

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

    recut: bool = False # Outline by Nano Banana 3: Refine Masks must not replace it with SAM3's

class ClickRecord(BaseModel):
    """One refinement click in the editor."""
    obj_id: str                # Mask the click refined
    point: List[int]           # [x, y]
    label: int                 # 1=Include, 0=Exclude
    selected: List[str] = []   # Masks selected when the click was made
    brush_radius: int = 0      # 0 = SAM click, >0 = exact local brush
    auto: bool = False         # Added by Refine Masks (center point), not by a click

class GlobalStore(BaseModel):
    image_path: Optional[str] = None
    objects: Dict[str, ObjectState] = {}
    deleted: Dict[str, ObjectState] = {} # Removed in the editor, can be restored
    clicks: List[ClickRecord] = [] # Refinement clicks in order; the source of each mask's points
    import_review: Dict[str, Any] = Field(default_factory=dict)
    refined: bool = False # Refine Masks was applied and no mask changed shape since
    merges: List[Dict[str, Any]] = [] # Merges on this image, newest last, for undo (not saved)
    _steps: List[Any] = PrivateAttr(default_factory=list) # history.Step, newest last (not saved)

class ProjectState(BaseModel):
    playlist: List[str] = []
    current_index: int = -1
    annotations: Dict[str, GlobalStore] = {}
    prompt_history: List[str] = []
    class_name_history: List[str] = []
    label_map: Dict[str, str] = {} # class_name -> label used on export
