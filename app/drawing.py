"""Named editable strokes in a 640 x 400 coordinate space."""
import math
import re

COLORS = {"ink": "#243550", "black": "#152030", "blue": "#2464db", "red": "#d84445",
          "green": "#198356", "yellow": "#e6a415", "orange": "#eb7026", "purple": "#794bc8",
          "pink": "#e14e8d", "brown": "#935638", "teal": "#078c91", "gray": "#677789"}


def box(x, y, w, h):
    return [[x, y], [x+w, y], [x+w, y+h], [x, y+h], [x, y]]


def ring(x, y, radius, star=False):
    n = 10 if star else 40
    points = []
    for i in range(n):
        r = radius * (.44 if star and i % 2 else 1)
        theta = math.tau*i/n - math.pi/2
        points.append([round(x+r*math.cos(theta)), round(y+r*math.sin(theta))])
    return points + points[:1]


SHAPES = {
    "flower": [("stem", "green", [[320, 164], [320, 351]]),
               ("leaf", "green", [[320, 294], [279, 288], [247, 248], [293, 256], [320, 294]]),
               *[(f"petal {i+1}", "pink", ring(320+round(55*math.cos(i*math.tau/6)),
                                                144+round(55*math.sin(i*math.tau/6)), 27))
                 for i in range(6)],
               ("center", "yellow", ring(320, 144, 28))],
    "house": [("walls", "ink", box(196, 196, 246, 156)),
              ("roof", "red", [[166, 196], [319, 76], [472, 196], [166, 196]]),
              ("door", "brown", box(294, 257, 50, 95)),
              ("left window", "blue", box(218, 227, 49, 50)),
              ("right window", "blue", box(371, 227, 49, 50))],
    "tree": [("trunk", "brown", box(516, 252, 23, 100)),
             ("leaves", "green", [[469, 252], [527, 120], [587, 252], [469, 252]])],
    "sun": [("sun", "orange", ring(92, 74, 37))],
    "star": [("star", "purple", ring(500, 68, 44, True))],
    "circle": [("circle", "teal", ring(320, 200, 94))],
    "square": [("square", "blue", box(232, 112, 176, 176))],
    "rectangle": [("rectangle", "blue", box(190, 122, 260, 156))],
    "triangle": [("triangle", "red", [[200, 300], [320, 94], [440, 300], [200, 300]])],
    "line": [("line", "ink", [[144, 200], [496, 200]])],
}


def validate(points):
    if (not isinstance(points, list) or not 2 <= len(points) <= 80 or
            any(not isinstance(p, list) or len(p) != 2 or any(type(n) is not int for n in p)
                or not (5 <= p[0] <= 635 and 5 <= p[1] <= 395) for p in points)):
        raise ValueError("Stroke outside the canvas or too complex.")
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    if not 4 <= length <= 3500:
        raise ValueError("Stroke too short or too long.")


def trace(points, spacing=12):
    validate(points)
    yield points[0]
    for a, b in zip(points, points[1:]):
        count = max(1, math.ceil(math.dist(a, b) / spacing))
        for i in range(1, count+1):
            yield [round(x + (y-x)*i/count) for x, y in zip(a, b)]


def edit(scene, op, target, value, points, last):
    target = target.lower().removeprefix("the ").strip()
    if target in ("it", "that", "last"):
        target = last
    if op in ("draw", "stroke"):
        if op == "draw":
            if target not in SHAPES:
                raise ValueError("Unknown shape. Use a house, tree, sun, star or basic shape.")
            shapes = SHAPES[target]
        else:
            if not re.fullmatch(r"[a-z][a-z0-9 ]{0,29}", target) or target in ("it", "last", "that"):
                raise ValueError("Give this stroke a short unique name.")
            shapes = [(target, "ink", points)]
        if len(scene)+len(shapes) > 40:
            raise ValueError("The canvas holds 40 editable strokes.")
    elif op in ("move", "color"):
        if target not in scene:
            raise ValueError("Choose an existing stroke by name.")
        old = scene[target]
        path = old["points"]
        if op == "move":
            if not re.fullmatch(r"-?\d{1,3}, ?-?\d{1,3}", value):
                raise ValueError("Use a horizontal and vertical pixel offset.")
            dx, dy = map(int, value.split(","))
            path = [[x+dx, y+dy] for x, y in path]
            value = old["color"]
        if not value:
            raise ValueError("Choose a color.")
        shapes = [(target, value, path)]
    else:
        raise ValueError("Unknown canvas action.")
    for name, default, path in shapes:
        color = value.lower() if value else default
        if color not in COLORS:
            raise ValueError("Choose a supported color.")
        validate(path)
        if op in ("draw", "stroke") and name in scene:
            raise ValueError(f"{name.title()} already exists. Move or recolor it.")
        yield name, {"color": color, "points": path}
