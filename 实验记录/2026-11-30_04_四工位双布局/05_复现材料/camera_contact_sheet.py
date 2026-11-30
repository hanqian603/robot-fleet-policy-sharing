"""Assemble simulator renders of the four stations at the same initial task state."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[1]/"02_图片与回放"
layouts=(("moving_table","Arm and table move together"),("fixed_table","Arm moves, table fixed"))
offsets=(-9,-3,3,9)
for camera in ("front","wrist"):
    sheet=Image.new("RGB",(1168,666),"white")
    draw=ImageDraw.Draw(sheet)
    headline=ImageFont.load_default(size=19)
    body=ImageFont.load_default(size=15)
    draw.text((25,17),f"{camera.capitalize()} camera | Open the middle drawer | LIBERO state 0",
              fill="#172337",font=headline)
    for row,(layout,name) in enumerate(layouts):
        top=53+row*300
        draw.text((25,top),name,fill="#172337",font=headline)
        for index,cm in enumerate(offsets,1):
            x=25+(index-1)*285
            source=root/"images"/f"{layout}-S{index}-T1-{camera}.png"
            with Image.open(source) as im:
                sheet.paste(im.convert("RGB"),(x,top+24))
            draw.text((x,top+281),f"Station {index}   {cm:+d} cm",fill="#172337",font=body)
    sheet.save(root/f"{camera}-camera-stations.png")
