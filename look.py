import base64, io, os
from PIL import Image

SVG = """<svg viewBox='0 0 100 100' width='92' height='92' xmlns='http://www.w3.org/2000/svg'>
<circle cx='50' cy='50' r='48' fill='rgba(255,255,255,.18)'/>
<circle cx='46' cy='60' r='24' fill='#e53935'/>
<ellipse cx='38' cy='52' rx='5' ry='9' fill='#ff8a80' opacity='.6' transform='rotate(25 38 52)'/>
<path d='M46 38 L40 30 L46 33 L48 26 L51 33 L58 29 L52 38 Z' fill='#2e7d32'/>
<path d='M62 32 C80 20 92 32 84 46 C72 48 64 42 62 32 Z' fill='#66bb6a'/>
<path d='M64 35 C72 36 78 40 83 45' stroke='#e8f5e9' stroke-width='1.5' fill='none'/>
<path d='M20 22 L14 38 M20 22 L28 12 M14 38 L26 44' stroke='#fff59d' stroke-width='1'/>
<circle cx='20' cy='22' r='3' fill='#fff59d'/><circle cx='14' cy='38' r='2.5' fill='#fff59d'/>
<circle cx='28' cy='12' r='2.5' fill='#fff59d'/><circle cx='26' cy='44' r='2' fill='#fff59d'/>
</svg>"""

def _logo():
    here = os.path.dirname(os.path.abspath(__file__))
    for n in ["logo.png", "logo.jpg", "logo.jpeg", "logo.webp"]:
        p = os.path.join(here, n)
        if os.path.exists(p):
            try:
                im = Image.open(p).convert("RGBA")
                im.thumbnail((240, 240))
                buf = io.BytesIO(); im.save(buf, "PNG")
                b = base64.b64encode(buf.getvalue()).decode()
                return "<img class='logo' src='data:image/png;base64," + b + "' alt='OAV'>"
            except Exception:
                pass
    return "<div class='logo badge'>OAV</div>"

def hero_html():
    return ("<div class='hero'><div class='hl'>" + _leaf() + "</div><div class='hc'>"
            "<h1>🌿 AI Crop Doctor</h1><h2>फसल डॉक्टर &nbsp;•&nbsp; ଫସଲ ଡାକ୍ତର</h2>"
            "<p>Tomato leaf disease detection with cheap cure advice in English, Hindi and Odia</p>"
            "<p style='font-size:.85em'>Use a close-up photo of ONE leaf • एक पत्ती की नज़दीक से फोटो लें • ଗୋଟିଏ ପତ୍ରର ପାଖରୁ ଫଟୋ ନିଅନ୍ତୁ</p>"
            "<span class='tag'>Science Exhibition • Artificial Intelligence for Better Life</span>"
            "</div><div class='hr'>" + _logo() + "</div></div>")

CSS2 = """<style>
.gradio-container{background:
 radial-gradient(circle at 8% 6%,rgba(255,235,120,.55) 0,transparent 32%),
 radial-gradient(circle at 95% 12%,rgba(129,199,132,.55) 0,transparent 38%),
 radial-gradient(circle at 90% 92%,rgba(255,138,128,.35) 0,transparent 34%),
 radial-gradient(circle at 5% 90%,rgba(174,213,129,.5) 0,transparent 36%),
 linear-gradient(160deg,#e3f4e1,#f6fbe9 52%,#fff4d6) !important;background-attachment:fixed !important}
.block,.form{background:rgba(255,255,255,.82) !important;border-radius:16px !important}
.hero{display:flex;align-items:center;justify-content:space-between;gap:14px;position:relative;overflow:hidden;
 background:linear-gradient(120deg,#1b5e20,#2e7d32 45%,#7cb342 80%,#c0ca33) !important}
.hero::after{content:'🍅';position:absolute;right:130px;bottom:-16px;font-size:72px;opacity:.15}
.hc{flex:1;text-align:center}
.hl svg{width:92px;height:92px;display:block}
.logo{height:88px;width:88px;object-fit:contain;background:#fff;border-radius:50%;padding:6px;box-shadow:0 4px 14px rgba(0,0,0,.25)}
.badge{display:flex;align-items:center;justify-content:center;font-weight:800;color:#1b5e20;font-size:1.3em;padding:0}
.tag{display:inline-block;margin-top:.6em;background:rgba(255,255,255,.22);padding:.15em .9em;border-radius:999px;font-size:.8em}
@media(max-width:640px){.hero{flex-wrap:wrap;justify-content:center}.hc{order:3;flex-basis:100%}.hl svg,.logo{width:60px;height:60px}}
</style>"""


HERO_FIX = True
CSS2 += """<style>
.hero{padding:26px 30px !important;
 background:linear-gradient(120deg,#0b3d17,#1b5e20 40%,#2e7d32 75%,#558b2f) !important}
.hero h1,.hero h2,.hero p,.hero .tag,.hero span{color:#ffffff !important;
 text-shadow:0 2px 8px rgba(0,0,0,.55) !important;opacity:1 !important}
.hero h1{font-size:2.6em !important;font-weight:800 !important;letter-spacing:.5px}
.hero h2{font-size:1.7em !important;font-weight:700 !important;color:#fff59d !important}
.hero p{font-size:1.1em !important;font-weight:500 !important}
.hero .tag{background:rgba(0,0,0,.28) !important;font-size:.95em !important;font-weight:600 !important;padding:.25em 1em !important}
.hero .logo{height:130px !important;width:130px !important;padding:8px !important;
 box-shadow:0 6px 20px rgba(0,0,0,.4) !important}
.hero .badge{font-size:1.8em !important}
.hl svg{width:120px !important;height:120px !important}
@media(max-width:640px){.hero h1{font-size:1.8em !important}.hero h2{font-size:1.2em !important}
 .hero .logo{height:80px !important;width:80px !important}.hl svg{width:70px !important;height:70px !important}}
</style>"""


def _leaf():
    here = os.path.dirname(os.path.abspath(__file__))
    q = os.path.join(here, "leaf_logo.png")
    if os.path.exists(q):
        try:
            im = Image.open(q).convert("RGBA")
            im.thumbnail((360, 360))
            buf = io.BytesIO(); im.save(buf, "PNG")
            return "<img class='leaf' src='data:image/png;base64," + base64.b64encode(buf.getvalue()).decode() + "' alt='AI Crop Doctor'>"
        except Exception:
            pass
    return SVG

CSS2 += """<style>
.hero::after{content:none !important}
.hero .leaf{height:130px;width:130px;object-fit:contain;background:#fff;border-radius:50%;padding:12px;box-shadow:0 6px 20px rgba(0,0,0,.4)}
.hero .logo{border-radius:18px !important;height:140px !important;width:140px !important}
@media(max-width:640px){.hero .leaf,.hero .logo{height:80px !important;width:80px !important}}
</style>"""
