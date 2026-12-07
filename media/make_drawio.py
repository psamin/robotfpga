"""Generates build/brief/portfolio/kr260_system.drawio (open in draw.io / diagrams.net).

Export:  draw.io.exe -x -f png -s 2 -b 20 -o kr260_system.png kr260_system.drawio
"""
from xml.sax.saxutils import escape

cells, n = [], [1]
FONT = "fontFamily=Helvetica;fontSize=11;fontColor=#222222;"
ACC = "strokeColor=#1f4e79;strokeWidth=2;fontColor=#1f4e79;fontStyle=1;"   # the control loop's data path
GRY = "strokeColor=#7a7a7a;strokeWidth=1;"                                 # plumbing


def nid():
    n[0] += 1
    return f"c{n[0]}"


def q(s):
    return escape(s, {'"': "&quot;"})


def box(x, y, w, h, label, style=""):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="{q(label)}" style="{FONT}whiteSpace=wrap;html=1;{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def edge(a, b, label="", style="", pts=(), lx=None, off=None):
    i = nid()
    p = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts)
    arr = f'<Array as="points">{p}</Array>' if pts else ""
    gx = f' x="{lx}"' if lx is not None else ""
    if off:
        arr += f'<mxPoint x="{off[0]}" y="{off[1]}" as="offset"/>'
    cells.append(f'<mxCell id="{i}" value="{q(label)}" style="{FONT}edgeStyle=orthogonalEdgeStyle;rounded=1;arcSize=6;html=1;'
                 f'endArrow=block;endFill=1;endSize=5;startSize=5;labelBackgroundColor=#ffffff;{style}" edge="1" parent="1" '
                 f'source="{a}" target="{b}"><mxGeometry{gx} relative="1" as="geometry">{arr}</mxGeometry></mxCell>')


TITLE = "verticalAlign=top;align=left;spacingLeft=10;spacingTop=6;fontStyle=1;fontSize=12;"
GROUP = "rounded=1;arcSize=3;dashed=1;dashPattern=6 4;fillColor=none;strokeColor=#8a8a8a;" + TITLE
PS = "rounded=1;arcSize=2;fillColor=#eaf1fb;strokeColor=#6c8ebf;" + TITLE
PL = "rounded=1;arcSize=2;fillColor=#ebf6e6;strokeColor=#82b366;" + TITLE
ENG = "rounded=1;arcSize=2;fillColor=#ffffff;strokeColor=#82b366;verticalAlign=top;align=right;spacingRight=10;spacingTop=6;fontStyle=1;"
SW = "rounded=1;arcSize=8;fillColor=#ffffff;strokeColor=#6c8ebf;"
HW = "rounded=1;arcSize=8;fillColor=#ffffff;strokeColor=#555555;"
PORT = "rounded=0;fillColor=#f2f2f2;strokeColor=#7a7a7a;fontSize=10;"
MAC = "rounded=1;arcSize=6;fillColor=#fff2cc;strokeColor=#d6b656;"
VEC = "rounded=1;arcSize=8;fillColor=#fdf7e3;strokeColor=#d6b656;fontSize=10;"
DEV = "rounded=1;arcSize=8;fillColor=#f5f5f5;strokeColor=#666666;"
MEM = "rounded=1;arcSize=6;fillColor=#fbe9e7;strokeColor=#b85450;"
SMALL = '<font style="font-size:10px;color:#555555">'

# ---- containers (drawn first, behind) ----
box(232, 30, 1286, 640, "KR260 Robotics Starter Kit", GROUP)
box(350, 58, 1154, 598, "K26 SOM · XCK26 (Zynq UltraScale+)", GROUP)
box(368, 90, 562, 455, "Processing system · 4× Arm Cortex-A53 · Linux", PS)
box(1000, 90, 490, 455, "Programmable logic · 250 MHz", PL)
box(1015, 200, 460, 330, "float_top_0 · command-list engine (Vitis HLS)", ENG)

# ---- off-board ----
cam_f = box(20, 120, 170, 56, f"<b>Front camera</b><br>{SMALL}Logitech C920 · USB</font>", DEV)
cam_w = box(20, 230, 170, 56, f"<b>Wrist camera</b><br>{SMALL}USB UVC</font>", DEV)
hub = box(20, 330, 170, 40, "USB 2.0 hub", DEV)
ser = box(20, 420, 170, 40, "USB–serial adapter", DEV)
arm = box(20, 510, 170, 60, f"<b>SO-101 follower arm</b><br>{SMALL}6 serial-bus servos</font>", DEV)
usbp = box(250, 300, 80, 220, "USB 2.0<br>ports", HW)

# ---- processing system ----
client = box(410, 160, 150, 140, f"<b>Robot client</b><br>{SMALL}LeRobot RobotClient<br>camera capture<br>30 Hz control loop<br>action queue · arm guard</font>", SW)
server = box(620, 160, 150, 140, f"<b>Policy server</b><br>{SMALL}LeRobot PolicyServer<br>pre/post-processing<br>command-list scheduler<br>2 chunks in flight</font>", SW)
shm = box(410, 330, 300, 40, f"<b>Shared memory</b> {SMALL}· observation hand-off, 1.9 MB</font>", SW)
xrt = box(620, 400, 150, 40, "XRT runtime · zocl", SW)
usbc = box(380, 470, 150, 50, "USB controller", HW)
ddrc = box(580, 470, 150, 50, "DDR controller", HW)
hpm0 = box(810, 140, 100, 40, "M_AXI_HPM0_FPD", PORT)
hp = box(810, 300, 100, 46, "S_AXI_HP0–3_FPD<br>4 × 128-bit", PORT)
hpc0 = box(810, 370, 100, 46, "S_AXI_HPC0_FPD<br>128-bit", PORT)

# ---- programmable logic ----
ic = box(1020, 140, 140, 40, "AXI interconnect", HW)
ctrl = box(1030, 240, 140, 40, "Control registers", HW)
fetch = box(1190, 240, 120, 40, "Command fetch<br>and decode", HW)
wst = box(1030, 300, 140, 46, "Weight streamers ×4", HW)
act = box(1030, 370, 140, 46, "Activation load/store", HW)
wbuf = box(1190, 303, 120, 40, "wbuf · UltraRAM", HW)
xbuf = box(1190, 373, 120, 40, "xbuf · UltraRAM", HW)
mac = box(1330, 240, 130, 254, "<b>32 × 32 int16<br>MAC array</b><br><br>" + SMALL +
          "1,024 DSP48E2<br>hand-written RTL<br><br>weights flow down<br>the A cascade,<br>sums drain through<br>the P cascade</font>", MAC)
deq = box(1030, 440, 140, 54, "Dequant epilogue<br>" + SMALL + "64 DSP48E2</font>", VEC)
vec = box(1190, 440, 120, 54, "<b>Vector units</b><br>layer norm · activation<br>rotary · softmax", VEC)

ddr = box(368, 575, 1122, 50, "<b>DDR4 · 4 GB</b> &nbsp;&nbsp;" + SMALL + "int16 weights · activations · command list</font>", MEM)

# ---- connections: the loop (accent) ----
edge(cam_f, usbp, "① MJPEG, 30 fps", ACC + "exitX=1;exitY=0.5;entryX=0.5;entryY=0;", pts=[(290, 148)], lx=0.3)
edge(cam_w, hub, "MJPEG, 30 fps", GRY)
edge(hub, usbp, "", GRY + "startArrow=block;startFill=1;exitX=1;exitY=0.5;entryX=0;entryY=0.227;")
edge(ser, hub, "", GRY + "startArrow=block;startFill=1;")
edge(arm, ser, "⑥ joint goals", ACC + "startArrow=block;startFill=1;")
edge(usbp, usbc, "", GRY + "startArrow=block;startFill=1;exitX=1;exitY=0.886;entryX=0;entryY=0.5;")
edge(usbc, client, "", ACC + "startArrow=block;startFill=1;exitX=0.1;exitY=0;entryX=0;entryY=0.5;", pts=[(395, 230)])
edge(client, shm, "② observation", ACC + "exitX=0.5;exitY=1;entryX=0.25;entryY=0;")
edge(shm, server, "", ACC + "exitX=0.9;exitY=0;entryX=0.4;entryY=1;")
edge(server, client, "⑤ 50-action chunk, every 0.77 s", ACC + "exitX=0.5;exitY=0;entryX=0.5;entryY=0;", pts=[(695, 138), (485, 138)])
edge(server, xrt, "③ run list", ACC + "exitX=0.87;exitY=1;entryX=0.87;entryY=0;")
edge(xrt, hpm0, "", ACC + "exitX=1;exitY=0.5;entryX=0;entryY=0.5;", pts=[(788, 420), (788, 160)])
edge(hpm0, ic, "AXI4-Lite", ACC, off=(0, -12))
edge(ic, ctrl, "", ACC + "exitX=0.57;exitY=1;entryX=0.5;entryY=0;")
edge(ctrl, fetch, "", ACC)
edge(hp, wst, "④ weights", ACC + "startArrow=block;startFill=1;", off=(0, -12))
edge(hpc0, act, "", GRY + "startArrow=block;startFill=1;")
edge(wst, wbuf, "", ACC)
edge(act, xbuf, "", GRY + "startArrow=block;startFill=1;")
edge(wbuf, mac, "", ACC + "exitX=1;exitY=0.5;entryX=0;entryY=0.327;")
edge(xbuf, mac, "", GRY + "exitX=1;exitY=0.5;entryX=0;entryY=0.602;")
edge(xbuf, vec, "", GRY + "startArrow=block;startFill=1;exitX=0.5;exitY=1;entryX=0.5;entryY=0;")
edge(mac, deq, "", GRY + "exitX=0.5;exitY=1;entryX=0.5;entryY=1;", pts=[(1395, 512), (1100, 512)])
edge(deq, act, "", GRY + "exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
edge(hp, ddrc, "", GRY + "startArrow=block;startFill=1;exitX=0;exitY=0.5;entryX=1;entryY=0.3;", pts=[(800, 323), (800, 485)])
edge(hpc0, ddrc, "", GRY + "startArrow=block;startFill=1;exitX=0.5;exitY=1;entryX=1;entryY=0.7;", pts=[(860, 505)])
edge(ddrc, ddr, "", GRY + "startArrow=block;startFill=1;exitX=0.5;exitY=1;entryX=0.25579;entryY=0;")

box(20, 682, 1490, 44,
    "One control step: <b>①</b> cameras stream frames &nbsp;→&nbsp; <b>②</b> the client hands the latest observation to the policy server "
    "&nbsp;→&nbsp; <b>③</b> the server starts the command list on the FPGA &nbsp;→&nbsp; <b>④</b> the engine streams int16 weights from DDR "
    "through the MAC array and vector units &nbsp;→&nbsp; <b>⑤</b> a 50-action chunk (1.67 s of motion) returns every 0.77 s "
    "&nbsp;→&nbsp; <b>⑥</b> the client sends one joint goal every 33 ms.",
    "text;align=left;verticalAlign=top;fontSize=11;fillColor=none;strokeColor=none;")

xml = ('<mxfile host="drawio"><diagram name="KR260 system" id="kr260"><mxGraphModel dx="1480" dy="740" grid="1" gridSize="10" '
       'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1530" pageHeight="740" math="0" shadow="0">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
open("build/brief/portfolio/kr260_system.drawio", "w", encoding="utf-8").write(xml)
print("cells", len(cells))
