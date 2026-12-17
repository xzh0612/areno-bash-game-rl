"""从训练日志提取 reward_mean 曲线，计算滑动平均并生成可视化 HTML。"""
import re
import sys
from pathlib import Path

LOG = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/areno-train.log")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "training_report.html")

pat = re.compile(r"step=(\d+) metric=reward_mean value=([0-9.]+)")
points = []
for line in LOG.read_text(errors="ignore").splitlines():
    m = pat.search(line)
    if m:
        points.append((int(m.group(1)), float(m.group(2))))

if not points:
    print("未找到 reward 记录")
    sys.exit(1)

steps = [p[0] for p in points]
rewards = [p[1] for p in points]

# 滑动平均（窗口 10）
window = 10
ma = []
for i in range(len(rewards)):
    lo = max(0, i - window + 1)
    ma.append(sum(rewards[lo:i + 1]) / (i - lo + 1))

# 分段均值：前1/3 vs 后1/3
n = len(rewards)
third = max(1, n // 3)
early = sum(rewards[:third]) / third
late = sum(rewards[-third:]) / min(third, n - (n - third))

print(f"记录步数: {n}  首步: {steps[0]}  末步: {steps[-1]}")
print(f"早期均值(前{third}步): {early:.4f}")
print(f"后期均值(后{third}步): {late:.4f}")
print(f"全程均值: {sum(rewards)/n:.4f}")
print(f"最低/最高单步: {min(rewards):.4f} / {max(rewards):.4f}")

def polyline(vals, color, width=2):
    if len(vals) < 2:
        return ""
    xs = [40 + (s - steps[0]) / max(1, steps[-1] - steps[0]) * 880 for s in steps]
    ys = [340 - v * 300 for v in vals]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"/>'

svg = f'''<svg viewBox="0 0 960 400" xmlns="http://www.w3.org/2000/svg" style="background:#fff">
  <line x1="40" y1="340" x2="920" y2="340" stroke="#999"/>
  <line x1="40" y1="40" x2="40" y2="340" stroke="#999"/>
  {''.join(f'<line x1="40" y1="{40+i*60}" x2="920" y2="{40+i*60}" stroke="#eee"/><text x="10" y="{44+i*60}" font-size="12" fill="#666">{1.0-i*0.2:.1f}</text>' for i in range(6))}
  {polyline(rewards, '#c0392b', 1)}
  {polyline(ma, '#2980b9', 3)}
  <text x="40" y="25" font-size="13" fill="#333">巴什博弈 GSPO 训练 reward 曲线（细线=单步，粗线=10步滑动平均）</text>
  <text x="40" y="375" font-size="12" fill="#666">step {steps[0]}</text>
  <text x="860" y="375" font-size="12" fill="#666">step {steps[-1]}</text>
</svg>'''

html = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>AReno 巴什博弈训练报告</title>
<style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1000px;margin:32px auto;color:#222}}
table{{border-collapse:collapse;margin:16px 0}}td,th{{border:1px solid #ddd;padding:6px 12px}}th{{background:#f5f5f5}}</style></head><body>
<h1>AReno 巴什博弈 GSPO 训练结果</h1>
<table>
<tr><th>记录步数</th><td>{n}</td></tr>
<tr><th>首步 / 末步</th><td>{steps[0]} / {steps[-1]}</td></tr>
<tr><th>早期均值（前{third}步）</th><td>{early:.4f}</td></tr>
<tr><th>后期均值（后{third}步）</th><td>{late:.4f}</td></tr>
<tr><th>全程均值</th><td>{sum(rewards)/n:.4f}</td></tr>
<tr><th>单步最低 / 最高</th><td>{min(rewards):.4f} / {max(rewards):.4f}</td></tr>
</table>
{svg}
<p style="color:#666;font-size:13px">数据来源：{LOG}</p>
</body></html>'''
OUT.write_text(html)
print(f"已生成 {OUT}")
