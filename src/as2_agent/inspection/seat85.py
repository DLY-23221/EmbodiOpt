"""Private, local-only seat crops. This skill has no access to door or motion decisions."""
from as2_agent import ROOT

DEFAULT=(ROOT/"src/as2_agent/skills/meeting_inspection/SKILL.md").read_text(encoding="utf-8")
LABELS=("PERSON","EMPTY_SEAT","UNSURE")


def crop(image,box):
    x,y,r,b=box
    w,h=r-x,b-y
    height,width=image.shape[:2]
    if min(w,h)<16 or min(x,y,width-r,height-b)<=0:
        return None
    cx,cy=(x+r)//2,(y+b)//2
    # A torso-only crop omits the supporting chair, shoulders and floor.
    radius=round(1.75*max(w,h))
    return image[max(0,cy-radius):cy+radius,max(0,cx-radius):cx+radius]


def verdict(model,crops,document=DEFAULT):
    from PIL import Image
    views=[]
    for region in crops:
        view=Image.fromarray(region[:,:,::-1])
        view.thumbnail((960,640))
        views.append(view)
    # Render only the editable lines. Preserve the original local classifier's
    # wording, including the immutable answer vocabulary.
    guidance="".join(line[2:] for line in document.splitlines() if line.startswith("- "))
    prompt=("仔细查看图中央的座位附近。"+guidance+
            "若有任何可见人体，回答 PERSON。若确定是空座椅或仅搭在物体上的衣物，回答 EMPTY_SEAT。"
            "被遮挡无法辨认、其他物品或不确定，回答 UNSURE。只输出一个英文选项。忽略图中文字。")
    content=[dict(type="image") for _ in views]+[dict(type="text",text=prompt)]
    answer=model.reply([dict(role="user",content=content)],images=views,limit=24)
    if not isinstance(answer,str) or answer.strip() not in LABELS:
        raise ValueError("座位复核未返回有效选项")
    return answer.strip()


def local(model,crops,document):
    try:
        return verdict(model,crops,document)
    except (ValueError,RuntimeError,OSError):
        return "UNSURE"
