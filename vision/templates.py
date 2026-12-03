"""Upright teaching centerlines. Each entry preserves physical width and height."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceStroke:
    name: str
    points: tuple[tuple[float, float], ...]


def stroke(name, *points):
    return ReferenceStroke(name, points)


def arc(name, cx, cy, rx, ry, start=0, end=360):
    steps = max(8, round(abs(end - start) / 6))
    angles = (math.radians(start + (end - start) * i / steps) for i in range(steps + 1))
    return stroke(name, *((cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles))


LETTERS = {
    "A": (stroke("left diagonal", (.14,.9), (.5,.1)), stroke("right diagonal", (.5,.1), (.86,.9)),
          stroke("horizontal middle stroke", (.30,.56), (.70,.56))),
    "B": (stroke("left vertical stroke", (.21,.1), (.21,.9)),
          stroke("upper loop", (.21,.1), (.52,.1), (.67,.14), (.74,.24), (.72,.36), (.61,.46), (.21,.49)),
          stroke("lower loop", (.21,.49), (.56,.49), (.73,.55), (.79,.67), (.78,.77), (.68,.87), (.54,.9), (.21,.9))),
    "C": (arc("open curve", .5,.5,.34,.4, 43,317),),
    "D": (stroke("left vertical stroke", (.19,.1), (.19,.9)),
          stroke("right curve", (.19,.1), (.43,.1), (.60,.14), (.74,.26), (.81,.42), (.81,.58),
                 (.74,.74), (.60,.86), (.43,.9), (.19,.9))),
    "E": (stroke("left vertical stroke", (.23,.1), (.23,.9)),
          stroke("top horizontal stroke", (.23,.1), (.79,.1)),
          stroke("horizontal middle stroke", (.23,.49), (.70,.49)),
          stroke("bottom horizontal stroke", (.23,.9), (.79,.9))),
    "F": (stroke("left vertical stroke", (.23,.1), (.23,.9)),
          stroke("top horizontal stroke", (.23,.1), (.79,.1)),
          stroke("horizontal middle stroke", (.23,.49), (.70,.49))),
    "G": (arc("outer curve", .5,.5,.34,.4, 0,317),
          stroke("inward horizontal stroke", (.84,.50), (.54,.50))),
    "H": (stroke("left vertical stroke", (.20,.1), (.20,.9)),
          stroke("right vertical stroke", (.80,.1), (.80,.9)),
          stroke("horizontal middle stroke", (.20,.49), (.80,.49))),
    "I": (stroke("vertical stroke", (.5,.1), (.5,.9)),
          stroke("top horizontal stroke", (.28,.1), (.72,.1)),
          stroke("bottom horizontal stroke", (.28,.9), (.72,.9))),
    "J": (stroke("top horizontal stroke", (.35,.1), (.79,.1)),
          stroke("curved vertical stroke", (.65,.1), (.65,.69), (.62,.81), (.53,.89), (.41,.9),
                 (.30,.86), (.24,.78), (.22,.68))),
    "K": (stroke("left vertical stroke", (.22,.1), (.22,.9)),
          stroke("upper diagonal", (.79,.1), (.22,.57)),
          stroke("lower diagonal", (.40,.42), (.81,.9))),
    "L": (stroke("left vertical stroke", (.23,.1), (.23,.9)),
          stroke("bottom horizontal stroke", (.23,.9), (.78,.9))),
    "M": (stroke("left vertical stroke", (.12,.9), (.12,.1)),
          stroke("middle diagonals", (.12,.1), (.5,.65), (.88,.1)),
          stroke("right vertical stroke", (.88,.1), (.88,.9))),
    "N": (stroke("left vertical stroke", (.19,.9), (.19,.1)),
          stroke("middle diagonal", (.19,.1), (.81,.9)),
          stroke("right vertical stroke", (.81,.9), (.81,.1))),
    "O": (arc("oval outline", .5,.5,.32,.40),),
    "P": (stroke("left vertical stroke", (.22,.1), (.22,.9)),
          stroke("upper loop", (.22,.1), (.54,.1), (.69,.14), (.77,.24), (.77,.35), (.70,.44),
                 (.56,.49), (.22,.49))),
    "Q": (arc("oval outline", .5,.5,.32,.40),
          stroke("lower diagonal tail", (.55,.68), (.84,.93))),
    "R": (stroke("left vertical stroke", (.22,.1), (.22,.9)),
          stroke("upper loop", (.22,.1), (.54,.1), (.69,.14), (.77,.24), (.77,.35), (.70,.44), (.56,.49), (.22,.49)),
          stroke("right diagonal", (.48,.49), (.81,.9))),
    "S": (stroke("curved stroke", (.80,.22), (.69,.13), (.52,.10), (.35,.13), (.24,.22), (.23,.32),
                 (.28,.41), (.44,.48), (.63,.53), (.75,.61), (.79,.71), (.76,.80), (.65,.88),
                 (.48,.90), (.32,.87), (.20,.77)),),
    "T": (stroke("top horizontal stroke", (.16,.1), (.84,.1)), stroke("vertical stroke", (.5,.1), (.5,.9))),
    "U": (stroke("U-shaped stroke", (.19,.1), (.19,.60), (.22,.74), (.31,.85), (.43,.90), (.57,.90),
                 (.69,.85), (.78,.74), (.81,.60), (.81,.1)),),
    "V": (stroke("left diagonal", (.14,.1), (.50,.9)), stroke("right diagonal", (.50,.9), (.86,.1))),
    "W": (stroke("left diagonals", (.08,.1), (.29,.9), (.50,.33)),
          stroke("right diagonals", (.50,.33), (.71,.9), (.92,.1))),
    "X": (stroke("descending diagonal", (.16,.1), (.84,.9)),
          stroke("rising diagonal", (.84,.1), (.16,.9))),
    "Y": (stroke("left diagonal", (.15,.1), (.50,.50)), stroke("right diagonal", (.85,.1), (.50,.50)),
          stroke("vertical stem", (.50,.50), (.50,.9))),
    "Z": (stroke("top horizontal stroke", (.18,.1), (.82,.1)),
          stroke("middle diagonal", (.82,.1), (.18,.9)),
          stroke("bottom horizontal stroke", (.18,.9), (.82,.9))),
}


def polygon(count, inner=1.0):
    points = []
    for i in range(count):
        a = 2 * math.pi * i / count - math.pi / 2
        radius = .40 * (inner if i % 2 else 1.0)
        points.append((.5 + radius * math.cos(a), .5 + radius * math.sin(a)))
    return stroke("outline", *points, points[0])


TEMPLATES = {f"LETTER:{label}": (strokes,) for label, strokes in LETTERS.items()}
TEMPLATES.update({
    "LETTER:I": (LETTERS["I"], (LETTERS["I"][0],)),
    "LETTER:J": (LETTERS["J"], (LETTERS["J"][1],)),
    "LETTER:A": (LETTERS["A"], (stroke("left diagonal", (.11,.9), (.49,.1)),
                              stroke("right diagonal", (.49,.1), (.89,.9)),
                              stroke("horizontal middle stroke", (.27,.62), (.76,.62)))),
    "LETTER:Q": (LETTERS["Q"], (LETTERS["Q"][0], stroke("lower diagonal tail", (.66,.76), (.86,.93)))),
    "SHAPE:CIRCLE": ((arc("outline", .5,.5,.4,.4),),),
    "SHAPE:SQUARE": (
        (stroke("outline", (.1,.1), (.9,.1), (.9,.9), (.1,.9), (.1,.1)),),
        (polygon(4),),
    ),
    "SHAPE:TRIANGLE": ((polygon(3),), (stroke("outline", (.5,.1), (.12,.9), (.88,.9), (.5,.1)),)),
    "SHAPE:STAR": ((polygon(10,.45),), (polygon(10,.58),)),
})
