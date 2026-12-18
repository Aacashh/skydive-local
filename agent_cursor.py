"""Independent visual pointer and run-local drawing surface."""
import time
import tkinter as tk
from ctypes import wintypes as w
from PIL import Image, ImageDraw

from drawing import trace
from windows_guard import user, api

position = api(user,"SetWindowPos",w.BOOL,w.HWND,w.HWND,w.INT,w.INT,w.INT,w.INT,w.UINT)
get_style = api(user,"GetWindowLongW",w.LONG,w.HWND,w.INT)
set_style = api(user,"SetWindowLongW",w.LONG,w.HWND,w.INT,w.LONG)
get_parent = api(user,"GetParent",w.HWND,w.HWND)
COLORS = {"Indigo":"#3d49cb","Rose":"#ed6990","Turquoise":"#00a5d4"}


def render_image(strokes,pointer,stop,deadline):
    img = Image.new("RGB",(640,400),"white")
    pen = ImageDraw.Draw(img)
    pointer("board",None)
    try:
        for _,name,points in strokes:
            color = COLORS.get(name,name)
            previous = None
            for pt in trace([list(p) for p in points],spacing=7):
                if stop.wait(.012) or time.monotonic()>=deadline:
                    raise RuntimeError("Drawing stopped.")
                if previous is not None:
                    segment = (*previous,*pt)
                    pen.line(segment,fill=color,width=2)
                    pointer("ink",(segment,color))
                previous = pt
        if stop.wait(.35):
            raise RuntimeError("Drawing stopped.")
        return img
    finally:
        pointer("hide",None)


class AgentCursor:
    def __init__(self,root):
        self.root = root
        self.board = None
        self.tip = tk.Toplevel(root)
        self.tip.overrideredirect(True)
        self.tip.geometry("78x38+32000+32000")
        self.tip.attributes("-transparentcolor","#ff00ff")
        c = tk.Canvas(self.tip,bg="#ff00ff",highlightthickness=0)
        c.pack(fill="both",expand=True)
        self.arrow(c,1,1)
        self.tip.update_idletasks()
        self.hwnd = get_parent(self.tip.winfo_id())
        # Layered, transparent to mouse events, tool window, never activate.
        set_style(self.hwnd,-20,get_style(self.hwnd,-20)|0x080800a0)
        self.hide()

    @staticmethod
    def arrow(canvas,x,y):
        canvas.delete("agent")
        canvas.create_polygon(x,y,x+7,y+25,x+12,y+15,x+24,y+10,fill="#00b89c",
                              outline="white",width=2,tags="agent")
        canvas.create_rectangle(x+15,y+15,x+75,y+35,fill="#006958",outline="",tags="agent")
        canvas.create_text(x+45,y+25,text="DIVE",font=("Segoe UI",9,"bold"),fill="white",tags="agent")

    def hide(self):
        position(self.hwnd,-1,0,0,0,0,0x93)
        if self.board:
            self.board.destroy()
            self.board = None

    def update(self,kind,data):
        if kind=="aim":
            x,y = data
            position(self.hwnd,-1,x+3,y+3,78,38,0x50)
        elif kind=="board":
            self.board = tk.Toplevel(self.root)
            self.board.title("AakashDive    /    Drawing for Paint")
            self.board.attributes("-topmost",True)
            self.board.protocol("WM_DELETE_WINDOW",lambda:self.root.event_generate("<Escape>"))
            self.canvas = tk.Canvas(self.board,width=640,height=400,bg="white",highlightthickness=0)
            self.canvas.pack()
        elif kind=="ink" and self.board:
            segment,color = data
            self.canvas.create_line(*segment,fill=color,width=2)
            self.arrow(self.canvas,*segment[-2:])
        elif kind=="hide":
            self.hide()
