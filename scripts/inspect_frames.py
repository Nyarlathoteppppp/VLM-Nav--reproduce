"""Build a self-contained frame viewer. All data stays on disk."""

import base64
import json
from pathlib import Path

from scripts.compare import summarize

DIRECTION = {"left": "左侧", "right": "右侧", "both": "两侧相当"}
ACTION = {"forward": "前进", "yaw_left": "左转", "yaw_right": "右转"}


def asset(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def build(upstream, flight, actions, comparison, output):
    source = upstream / "vlm_nav/flight_log" / flight["episode"]
    answers = comparison["responses"]
    summary = summarize(answers)
    panels, buttons = [], []
    for step, branch in zip(flight["steps"], actions["steps"], strict=True):
        i = step["frame"]
        scene = asset(source / f"scene/{i}.jpg")
        gray = asset(source / f"depth/{i}.jpg")
        changed = i in actions["changed_between_models"]
        buttons.append(f'<button class="{"changed" if changed else ""}" '
                       f'onclick="show({i})" aria-label="第 {i} 帧">{i:02}</button>')
        rows = []
        for model, label in [("jev", "Jev 1.14"), ("deepseek", "DeepSeek V4.1 Flash")]:
            orig = answers[f"log/{i}"][model]["direction"]
            mirror = answers[f"mirror/{i}"][model]["direction"]
            action = ACTION[branch[model]["action"]]
            rows.append(f"<tr><th>{label}</th><td>{DIRECTION[orig]}</td>"
                        f"<td>{DIRECTION[mirror]}</td><td><b>{action}</b></td></tr>")
        panels.append(f"""
        <section hidden>
          <div class="line"><h2>第 {i:02} 帧</h2><span>上一步为{ACTION[step['prev_action']]}　
          原流程预测{ACTION[step['prediction']]}</span></div>
          <div class="images">
            <figure><img src="{scene}" alt="场景"><figcaption>场景图 · 仅供对照</figcaption></figure>
            <figure><img src="{gray}" alt="日志深度图"><figcaption>输入深度图 · 越暗越近</figcaption></figure>
            <figure><img class="flip" src="{gray}" alt="镜像深度图"><figcaption>水平镜像 · 检查左右判断</figcaption></figure>
          </div>
          <div class="scroll"><table><thead><tr><th>视觉模块</th><th>原图</th><th>镜像</th>
          <th>FCN 动作（原图）</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
          <p>测试时只把前方障碍标志设为真，沿用该帧的航向、侧面状态和上一步动作。镜像仅用于检查方向判断。</p>
        </section>""")
    first = actions["changed_between_models"][-1] if actions["changed_between_models"] else 0
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    replacements = {
        "PANELS": "".join(panels), "BUTTONS": "".join(buttons), "FIRST": first,
        "JEV": summary["jev"]["mirror_consistent"], "DEEPSEEK": summary["deepseek"]["mirror_consistent"],
        "COUNT": len(flight["vlm_trigger_frames"]), "TOTAL": len(panels),
        "CHANGED": len(actions["changed_between_models"]),
    }
    for name, value in replacements.items():
        template = template.replace("{{" + name + "}}", str(value))
    output.write_text(template, encoding="utf-8")


if __name__ == "__main__":
    def saved(name):
        return json.loads(Path(f"results/{name}.json").read_text())

    build(Path(".cache/upstream"), saved("episode"), saved("actions"),
          saved("comparison"), Path(".cache/inspection.html"))
