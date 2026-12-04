"""Regenerate report figures and tables from a completed benchmark directory."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import numpy as np

BLUE, ORANGE, SLATE = "#126A7A", "#BE591D", "#344454"
COLORS = {64: BLUE, 256: ORANGE}
PROBES = (1, 4, 16)


def read_csv(folder, name):
    with (folder/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(folder, name):
    return json.loads((folder/name).read_text(encoding="utf-8"))


def prepare_fonts():
    families = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP",
                 "PingFang SC", "SimHei", "WenQuanYi Zen Hei"):
        if name in families:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            return True
    return False


def make_report(folder):
    folder = Path(folder)
    env = read_json(folder, "environment.json")
    models = read_csv(folder, "training.csv")
    rows = read_csv(folder, "search.csv")
    raw = read_csv(folder, "timings.csv")
    clusters = read_csv(folder, "cluster_sizes.csv")
    checks = read_json(folder, "checks.json")
    case = read_json(folder, "case.json")
    lookup = {(int(r["K"]), int(r["P"])): r for r in rows}
    sizes = {k: np.array([int(r["size"]) for r in clusters if int(r["K"]) == k])
             for k in COLORS}
    ref = lookup[0, 0]
    q = env["queries"]
    round_count = env["rounds"]
    with np.load(folder/"neighbors.npz", allow_pickle=False) as neighbors:
        truth = neighbors["exact_ids"]
        case_hits = []
        for (k, p), row in lookup.items():
            ids = neighbors[f"ids_{k}_{p}"]
            if ids.shape != (q, 10):
                raise ValueError(f"Unexpected result dimensions for {(k, p)}")
            hits = (truth[:, :, None] == ids[:, None, :]).any(axis=2)
            if not np.isclose(hits.mean(), float(row["recall"])):
                raise ValueError(f"Recomputed recall disagrees for {(k, p)}")
            if k == case["K"]:
                case_hits.append((p, hits[case["query"]].copy()))
        case_hits.sort(key=lambda t: t[0])
    if len(lookup) != 7 or len(raw) != 7*round_count:
        raise ValueError("Incomplete benchmark records")
    for k, counts in sizes.items():
        if len(counts) != k or counts.sum() != env["base"]:
            raise ValueError(f"Invalid cluster counts for K={k}")
    if len(checks) != 2 or any(c["unexplained_queries"] or
           c["matching_sets"] + c["tie_only"] != q for c in checks):
        raise ValueError("Full-scan validation failed")

    cn = prepare_fonts()

    def tr(chinese, english):
        return chinese if cn else english

    def finish(fig, name):
        fig.savefig(folder/name, dpi=210, bbox_inches="tight", pad_inches=.16)
        plt.close(fig)

    def area(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#D8E0E5", linewidth=.65)
        ax.set_axisbelow(True)

    def pair_bars(ax, column, title, ylabel):
        pos = np.arange(len(PROBES))
        for k, delta in ((64, -.2), (256, .2)):
            values = [float(lookup[k, p][column]) for p in PROBES]
            bars = ax.bar(pos+delta, values, .36, label=f"K={k}", color=COLORS[k])
            labels = ([f"{v:,.0f}" for v in values] if column == "candidates"
                      else [f"{v:.2f}" for v in values])
            ax.bar_label(bars, labels=labels, fontsize=8, padding=3)
        ax.set_xticks(pos, [f"P={p}" for p in PROBES])
        ax.set(title=title, ylabel=ylabel)
        ax.margins(y=.22)
        area(ax)

    # Two training quantities use separate axes and units.
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    pos = np.arange(2)
    for offset, key, label, color in [(-.19, "train_s", tr("训练", "Train"), BLUE),
                                      (.19, "add_s", tr("入库", "Add"), ORANGE)]:
        vals = [float(r[key]) for r in models]
        bars = ax.bar(pos+offset, vals, .34, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xticks(pos, [f"K={r['K']}" for r in models])
    ax.set(title=tr("训练与入库耗时", "Training and insertion"), ylabel=tr("秒", "Seconds"))
    ax.margins(y=.23); ax.legend(frameon=False); area(ax)
    values = [float(r["distortion"]) for r in models]
    bars = bx.bar(pos, values, .54, color=[BLUE, ORANGE])
    bx.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=4)
    bx.set_xticks(pos, [f"K={r['K']}" for r in models])
    bx.set(title=tr("独立查询的量化误差", "Distortion on held-out queries"),
           ylabel=tr("平均平方欧氏距离", "Mean squared L2 distance"))
    bx.margins(y=.19); area(bx)
    finish(fig, "training.png")

    fig, ax = plt.subplots(figsize=(7.3, 4.3), layout="constrained")
    for k, values in sizes.items():
        ordered = np.sort(values)
        ax.step(np.r_[0, ordered], np.r_[0, np.arange(1,k+1)*100/k],
                where="post", label=f"K={k}", color=COLORS[k], linewidth=2)
    ax.set(xlabel=tr("每簇向量数", "Vectors per cluster"),
           ylabel=tr("累计簇占比（%）", "Cumulative clusters (%)"),
           title=tr("底库向量在各簇中的分布", "Distribution of cluster sizes"))
    ax.set_ylim(0, 103); ax.legend(frameon=False); area(ax)
    finish(fig, "cluster_sizes.png")

    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    for k, color in COLORS.items():
        series = [lookup[k, p] for p in PROBES]
        x = np.array([float(r["ms_per_query"]) for r in series])
        y = np.array([float(r["recall"])*100 for r in series])
        ax.plot(x, y, "o-", lw=2, label=f"K={k}", color=color)
        for xx, yy, p in zip(x, y, PROBES):
            shift = (-12, 9) if k == 64 else (12, -15)
            ax.annotate(f"P={p}", (xx, yy), xytext=shift, ha="center",
                        textcoords="offset points", color=color, fontsize=9)
    ax.scatter(float(ref["ms_per_query"]), 100, marker="*", s=120, color=SLATE,
               label=tr("精确搜索", "Exact"))
    ax.axhline(90, color="#74838A", linestyle=":", label=tr("90% 目标", "90% target"))
    ax.set(xscale="log", ylim=(0, 110), title=tr("查询耗时与前十近邻召回率", "Time and top-10 recall"),
           xlabel=tr("批量查询摊销耗时（毫秒/条，对数刻度）", "Batch time per query (ms, log scale)"),
           ylabel=tr("前十近邻召回率（%）", "10-recall@10 (%)"))
    ax.legend(frameon=False, loc="lower right"); area(ax)
    finish(fig, "tradeoff.png")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    pair_bars(ax, "candidates", tr("每条查询扫描的候选数", "Candidates per query"),
              tr("向量数", "Vectors"))
    pair_bars(bx, "speedup", tr("相对精确搜索的加速倍数", "Speedup over exact"),
              tr("倍", "Times faster"))
    bx.axhline(1, color=SLATE, ls=":", lw=1)
    ax.legend(frameon=False)
    finish(fig, "candidates_speedup.png")

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    configs = list(lookup)
    for i, (k, p) in enumerate(configs):
        durations = [float(r["batch_s"])*1000/q for r in raw
                     if (int(r["K"]), int(r["P"])) == (k, p)]
        if len(durations) != round_count:
            raise ValueError(f"Missing timing rounds for {(k, p)}")
        median = float(np.median(durations))
        if not np.isclose(median, float(lookup[k,p]["ms_per_query"])):
            raise ValueError(f"Timing median disagrees for {(k, p)}")
        ax.scatter(i+np.linspace(-.19,.19,round_count), durations, s=26,
                   color=COLORS.get(k,SLATE), alpha=.73)
        ax.hlines(median,i-.24,i+.24,color=SLATE,lw=2)
    ax.set_xticks(range(len(configs)), [tr("精确", "Exact") if not k else f"{k}/{p}"
                                      for k,p in configs])
    ax.set(yscale="log", xlabel=tr("配置（中心数 / 访问簇数）", "Setting (K / P)"),
           ylabel=tr("毫秒/条（对数刻度）", "ms per query (log scale)"),
           title=tr("五轮独立计时与中位数", "Five timing rounds and medians"))
    area(ax)
    finish(fig, "timing_rounds.png")

    hit_array = np.array([h for _,h in case_hits],dtype=int)
    fig, ax = plt.subplots(figsize=(9.5, 3.2), layout="constrained")
    ax.imshow(hit_array, cmap=ListedColormap(["#EAEEF0", BLUE]), vmin=0, vmax=1,
              aspect="auto", interpolation="nearest")
    for i in range(hit_array.shape[0]):
        for j in range(hit_array.shape[1]):
            ax.text(j,i, "1" if hit_array[i,j] else "0",ha="center",va="center",
                    color="white" if hit_array[i,j] else "#58636A")
    ax.set_xticks(range(10), [str(v) for v in case["exact"]], fontsize=8)
    ax.set_yticks(range(len(case_hits)), [f"P={p}" for p,_ in case_hits])
    ax.set(xlabel=tr("精确前十近邻的底库 ID（按距离排序）", "Top-10 exact IDs in rank order"),
           title=tr(f"查询 {case['query']} 的近邻找回情况（1 为找回，0 为漏检）",
                    f"Query {case['query']}: retrieved (1) and missed (0) neighbors"))
    finish(fig, "query_case.png")

    def md_table(header, records):
        parts = ["| " + " | ".join(header) + " |", "|"+"---|"*len(header)]
        parts.extend("| "+" | ".join(map(str,r))+" |" for r in records)
        return "\n".join(parts)

    training = md_table(["中心数","训练（秒）","入库（秒）","量化误差","平均簇大小","最大簇","空簇"],
        [[r["K"],f"{float(r['train_s']):.4f}",f"{float(r['add_s']):.4f}",
          f"{float(r['distortion']):,.1f}",f"{float(r['mean_size']):,.1f}",
          r["max_size"],r["empty"]] for r in models])
    retrieval = md_table(["索引","K","P","候选数/条","召回率","毫秒/条","加速比"],
        [[r["method"],r["K"] if r["K"]!="0" else "—",r["P"] if r["P"]!="0" else "—",
          f"{float(r['candidates']):,.1f}",f"{100*float(r['recall']):.2f}%",
          f"{float(r['ms_per_query']):.4f}",f"{float(r['speedup']):.2f}×"] for r in rows])
    best = min((r for r in rows if float(r["recall"]) >= .9),
               key=lambda r: float(r["ms_per_query"]))
    r1, r2 = lookup[64,4], lookup[256,16]
    same_share = (f"同样访问 1/16 的簇，64/4 与 256/16 的平均候选数分别为 "
                  f"{float(r1['candidates']):,.0f} 和 {float(r2['candidates']):,.0f}，"
                  f"召回率分别为 {float(r1['recall']):.2%} 和 {float(r2['recall']):.2%}。")
    validations = md_table(["中心数","查询数","前十集合完全一致","仅边界并列","未解释差异"],
        [[c["K"],c["queries"],c["matching_sets"],c["tie_only"],len(c["unexplained_queries"])]
         for c in checks])
    case_caption = (f"K=256 时，固定查询 {case['query']}，三种设置分别找回 "
                    + "、".join(str(int(h.sum())) for _,h in case_hits) + " 个真正近邻。")
    if case["gained"]:
        item=case["gained"][0]
        case_caption += (f" 例如 ID {item['id']} 位于簇 {item['center']}，其中心距查询排名第 "
                         f"{item['center_rank']}，因此扩大搜索范围后可以找回。")
    name = "完整复现" if env["mode"] == "full" else "快速检查"
    setting = (f"K={best['K']}、P={best['P']}" if best["method"]=="IVFFlat" else "精确搜索")
    change = 1 - float(models[1]["distortion"])/float(models[0]["distortion"])
    training_note = (f"从 {models[0]['K']} 个中心增加到 {models[1]['K']} 个，独立查询到最近中心的"
                     f"平均平方欧氏距离变化了 {-change:.2%}。下图展示全部簇的实际大小。")
    blocks = [f"# SIFT1M 子集向量检索{name}结果",
        (f"{env['cpu']}，CPU 单线程，底库 {env['base']:,} 条，训练 {env['train_size']:,} 条，"
         f"独立查询 {q:,} 条。所有配置使用相同的查询批次，分别预热后轮换顺序测 {round_count} 轮。"),
        (f"在达到 90% 召回率的已测配置中，**{setting}** 的批量摊销耗时最低，"
         f"召回率 **{float(best['recall']):.2%}**，"
         f"**{float(best['ms_per_query']):.4f} 毫秒/条**，相对精确搜索 **{float(best['speedup']):.2f}×**。"),
        "## 聚类训练", training, "![训练耗时和量化误差](training.png)",
        training_note,
        "![簇大小的经验累计分布](cluster_sizes.png)",
        "## 检索质量与查询成本", retrieval, "![耗时与召回率](tradeoff.png)",
        same_share,"![候选规模与加速比](candidates_speedup.png)",
        "![五轮查询耗时，横线为中位数](timing_rounds.png)",
        "计时只包含整批 search 调用。毫秒/条由一批耗时除以查询数得到；五轮计时反映本次运行波动。"
        "加速比小于 1 表示这组配置比精确搜索更慢。",
        "## 单条查询与全簇校验",case_caption,"![单条查询的前十近邻命中矩阵](query_case.png)",
        validations, "## 复核用数据",
        "[训练表](training.csv) · [检索表](search.csv) · [逐轮计时](timings.csv) · "
        "[逐簇大小](cluster_sizes.csv) · [校验](checks.json) · [查询案例](case.json) · "
        "[环境与种子](environment.json) · [抽样行号与近邻 ID](neighbors.npz)"]
    (folder/"REPORT.md").write_text("\n\n".join(blocks)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    make_report(parser.parse_args().run)
