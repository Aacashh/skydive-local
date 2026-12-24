"""Independent visual pointer and run-local drawing surface."""
import time
import tkinter as tk
from ctypes import wintypes as w
from PIL import Image, ImageDraw

from app.drawing import trace
from app.windows_mouse import cursor, metric
from app.windows_guard import user, api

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
        self.following = False
        self.layout = None
        self.tip.geometry("100x66+32000+32000")
        self.tip.attributes("-transparentcolor","#ff00ff")
        c = tk.Canvas(self.tip,bg="#ff00ff",highlightthickness=0)
        c.pack(fill="both",expand=True)
        self.overlay = c
        self.tip.update_idletasks()
        self.hwnd = get_parent(self.tip.winfo_id())
        # Layered, transparent to mouse events, tool window, never activate.
        set_style(self.hwnd,-20,get_style(self.hwnd,-20)|0x080800a0)
        self.hide()

    @staticmethod
    def arrow(canvas, x, y, left=False, above=False):
        canvas.delete("agent")
        dark, cyan = "#091c30", "#43f5e1"
        # The desktop marker points inward from outside the Windows cursor.
        # The drawing canvas still uses the exact stroke position.
        dx, dy = (-1 if left else 1), (-1 if above else 1)
        points = (x,y,x+8*dx,y+25*dy,x+12*dx,y+13*dy,x+25*dx,y+8*dy)
        for color, width in (("white",5),(dark,3)):
            canvas.create_polygon(*points,fill=cyan,outline=color,width=width,
                                  joinstyle="round",tags="agent")
        canvas.create_line(x+4*dx,y+4*dy,x+12*dx,y+13*dy,fill=dark,width=2,tags="agent")
        bx, by = x+(-69 if left else 17), y+(-34 if above else 17)
        canvas.create_polygon(bx,by+5,bx+5,by,bx+52,by,bx+52,by+14,bx+47,by+19,
                              bx,by+19,fill=dark,outline=cyan,tags="agent")
        canvas.create_oval(bx+6,by+7,bx+11,by+12,fill=cyan,outline="",tags="agent")
        canvas.create_text(bx+31,by+9,text="DIVE",font=("Consolas",-12,"bold"),
                           fill="white",tags="agent")

    def place(self, x, y):
        # Keep the label inside the virtual desktop at the right and bottom.
        gap = max(32, metric(13) or 0) + 8  # SM_CXCURSOR plus outline clearance
        left = x+gap+72 >= metric(76)+metric(78)
        above = y+39 >= metric(77)+metric(79)
        layout = self.following, left, above
        ox, oy = (71 if left else 14), (36 if above else 14)
        if layout != self.layout:
            self.arrow(self.overlay,ox,oy,left=left,above=above)
            self.layout = layout
        position(self.hwnd,-1,x-ox+(-gap if left else gap),y-oy,100,66,0x50)

    def refresh(self):
        if self.following:
            try:
                self.place(*cursor())
            except RuntimeError:
                # Unavailable on a secure desktop. Never leave a stale marker.
                self.hide()

    def hide(self):
        self.following = False
        position(self.hwnd,-1,0,0,0,0,0x93)
        if self.board:
            self.board.destroy()
            self.board = None

    def update(self,kind,data):
        if kind=="follow":
            self.following = True
        elif kind=="aim":
            self.following = False
            self.place(*data)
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
            x,y = segment[-2:]
            self.arrow(self.canvas,x,y,left=x>568,above=y>361)
        elif kind=="hide":
            self.hide()
