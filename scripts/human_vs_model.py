"""Is the model as good as a second human? (B2.9)

Analysis of existing predictions only: nothing is fitted or selected, so scoring the random test
set here re-reads the frozen GATE predictions and does not re-use the test set for tuning.

Faces: Round 1 was labelled independently by two annotators (Jan and Cecilia); the two then
settled their disagreements together (adjudicate.py), which gives the benchmark label. Those
faces cover all 186 random-test faces and 122 validation faces (support faces are left out: the
trained models learned from them). Six-class labels are mapped to four classes (angry, sad,
fear -> negative); faces where either annotator said "uncertain" are dropped (the model cannot
abstain), and the count is reported.

Models (the three in the confusion figure, B2.4): zero-shot CLIP ViT-B/16 (face crop), raw
EmoNet, and the combined model (fusion_selected.csv, the 19 Nov 13:26 file that was scored).
Each file is checked against the published macro-F1 before use.

Yardstick. The adjudicated label was agreed by the same two annotators, so each human's score
against it is inflated (on every disagreement it equals one of them). The fair comparison is
therefore with ONE human at a time:
    human vs human   = Cohen's kappa(Jan, Cecilia)
    model vs a human = mean of kappa(model, Jan) and kappa(model, Cecilia)
with a paired founder-bootstrap CI (2,000 resamples, same draws as evaluate.py) on the difference.
Agreement with the adjudicated label (kappa, macro-F1) is reported too, with that caveat.
Last, faces are split into "the two humans agreed" vs "disagreed" (four-class level), with the
model's accuracy on each and, on disagreements, how often it sides with either human.

    uv run python scripts/human_vs_model.py

Writes results/tables/human_vs_model.{csv,md}, results/tables/human_vs_model_agreement.csv and
figures/human_vs_model.{pdf,png}.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_labels import load as load_annotator  # noqa: E402
from evaluate import N_BOOT, boot_weights, ci  # noqa: E402
from predictions import CLASSES, ROOT, load_faces, macro_f1, to_md  # noqa: E402

PRED = ROOT / "data" / "predictions"
RES = ROOT / "results" / "tables"
FIG = ROOT / "figures" / "human_vs_model"
SPLITS = [("test_random", "Random test"), ("validation", "Validation")]
SIX_TO_FOUR = {"neutral": "neutral", "happy": "happy", "surprised": "surprised",
               "angry": "negative", "sad": "negative", "fear": "negative"}
HUMANS = ["jan", "cecilia"]
MODELS = [  # (key, display name, file, published test_random macro-F1 from eval/headline)
    ("zeroshot", "Zero-shot CLIP", "clip_zeroshot_ViT-B-16_face.csv", "zeroshot ViT-B-16 face K=0"),
    ("emonet", "EmoNet", "emonet_4class.csv", "emonet"),
    ("combined", "Combined model", "fusion_selected.csv",
     "fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all"),
]
C = len(CLASSES)


def load_model(file: str, published_run: str) -> pd.Series:
    p = pd.read_csv(PRED / file)
    if "view" in p.columns:
        p = p[p["view"] == "face"]
    pred = p.drop_duplicates("face_id").set_index("face_id")["pred"]
    faces = load_faces("test_random")
    got = macro_f1(faces["label"], faces["face_id"].map(pred))
    want = pd.read_csv(ROOT / "eval" / "headline" / "test_random" / "metrics.csv").set_index("run").loc[published_run, "macro_F1"]
    assert abs(got - want) < 1e-6, f"{file}: macro-F1 {got:.4f} != published {want:.4f}"
    return pred


def pair_counts(a: np.ndarray, b: np.ndarray, founder_idx: np.ndarray, n_founders: int) -> np.ndarray:
    """[founder, label_a, label_b] counts."""
    ci_ = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((n_founders, C, C))
    np.add.at(cm, (founder_idx, [ci_[x] for x in a], [ci_[x] for x in b]), 1)
    return cm


def kappa_cm(cm: np.ndarray) -> np.ndarray:
    """Cohen's kappa from [..., C, C] counts."""
    n = cm.sum((-2, -1))
    po = np.trace(cm, axis1=-2, axis2=-1) / n
    pe = (cm.sum(-1) * cm.sum(-2)).sum(-1) / n**2
    return (po - pe) / (1 - pe)


def analyse(split: str, models: dict) -> tuple[list, list, dict]:
    faces = load_faces(split)
    faces = faces[faces["round"] == 1].copy()
    for h in HUMANS:
        faces[h] = faces["face_id"].map(load_annotator(h, "1")["label"])
    assert faces[HUMANS].notna().all().all(), "a Round 1 face lacks an annotator label"
    unsure = (faces[HUMANS] == "uncertain").any(axis=1)
    n_all, n_unsure = len(faces), int(unsure.sum())
    faces = faces[~unsure].copy()
    for h in HUMANS:
        faces[h] = faces[h].map(SIX_TO_FOUR)
    for key, pred in models.items():
        faces[key] = faces["face_id"].map(pred)
    assert faces[list(models)].notna().all().all()

    founders = sorted(faces["founder_id"].unique())
    f_idx = faces["founder_id"].map({f: i for i, f in enumerate(founders)}).to_numpy()
    w = boot_weights(len(founders), N_BOOT, seed=0)

    def k(a, b):  # point kappa and bootstrap draws
        cm = pair_counts(faces[a].to_numpy(), faces[b].to_numpy(), f_idx, len(founders))
        return float(kappa_cm(cm.sum(0))), kappa_cm(np.einsum("bf,fij->bij", w, cm))

    base = {"split": split, "n_faces": len(faces), "n_founders": len(founders),
            "n_dropped_uncertain": n_unsure, "n_round1": n_all}
    hh, hh_b = k("jan", "cecilia")
    rows = [{**base, "rater": "Human vs human (Jan vs Cecilia)", "kappa_one_human": hh,
             "kappa_ci_low": ci(hh_b)[0], "kappa_ci_high": ci(hh_b)[1],
             "agreement_one_human": float(np.mean(faces["jan"] == faces["cecilia"]))}]
    for h, other in [("jan", "cecilia"), ("cecilia", "jan")]:
        ka, _ = k(h, "label")
        rows.append({**base, "rater": f"{h.capitalize()} vs adjudicated", "kappa_adjudicated": ka,
                     "macro_F1_adjudicated": macro_f1(faces["label"], faces[h]),
                     "accuracy_adjudicated": float(np.mean(faces[h] == faces["label"]))})
    agreed = faces["jan"] == faces["cecilia"]
    split_rows = []
    for key, name, _, _ in MODELS:
        kj, kj_b = k(key, "jan")
        kc, kc_b = k(key, "cecilia")
        ka, _ = k(key, "label")
        mh_b = (kj_b + kc_b) / 2
        d_b = mh_b - hh_b
        rows.append({**base, "rater": f"{name} vs a human (mean of Jan, Cecilia)",
                     "kappa_one_human": (kj + kc) / 2, "kappa_ci_low": ci(mh_b)[0], "kappa_ci_high": ci(mh_b)[1],
                     "kappa_vs_jan": kj, "kappa_vs_cecilia": kc,
                     "agreement_one_human": float(np.mean([(faces[key] == faces[h]).mean() for h in HUMANS])),
                     "delta_vs_human_human": (kj + kc) / 2 - hh, "delta_ci_low": ci(d_b)[0], "delta_ci_high": ci(d_b)[1],
                     "kappa_adjudicated": ka, "macro_F1_adjudicated": macro_f1(faces["label"], faces[key]),
                     "accuracy_adjudicated": float(np.mean(faces[key] == faces["label"]))})
        correct = faces[key] == faces["label"]
        sides = (faces[key] == faces["jan"]) | (faces[key] == faces["cecilia"])
        split_rows.append({"split": split, "model": name,
                           "n_agreed": int(agreed.sum()), "n_disagreed": int((~agreed).sum()),
                           "accuracy_agreed": float(correct[agreed].mean()),
                           "accuracy_disagreed": float(correct[~agreed].mean()),
                           "sides_with_a_human_disagreed": float(sides[~agreed].mean()),
                           "macro_F1_agreed": macro_f1(faces.loc[agreed, "label"], faces.loc[agreed, key])})
    use = pd.DataFrame({r: faces[c].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
                        for r, c in [("Jan", "jan"), ("Cecilia", "cecilia"), ("Adjudicated", "label")]
                        + [(n, key) for key, n, _, _ in MODELS]}).T
    use.insert(0, "split", split)
    return rows, split_rows, use


def plot(d: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    order = ["Human vs human (Jan vs Cecilia)"] + [f"{n} vs a human (mean of Jan, Cecilia)" for _, n, _, _ in MODELS]
    short = ["Human\nvs human", "Zero-shot\nCLIP", "EmoNet", "Combined\nmodel"]
    colours = ["#52514e", "#2a78d6", "#eb6834", "#1baf7a"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
    for ax, (split, title) in zip(axes, SPLITS):
        r = d[(d["split"] == split)].set_index("rater").loc[order]
        y = r["kappa_one_human"].to_numpy()
        err = np.vstack([y - r["kappa_ci_low"], r["kappa_ci_high"] - y])
        x = np.arange(len(order))
        ax.bar(x, y, 0.62, color=colours, zorder=2)
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor="#3a3936", elinewidth=0.8, capsize=2, zorder=3)
        ax.axhline(y[0], color="#52514e", lw=0.7, ls="--", zorder=1)
        for xi, yi in zip(x, y):
            ax.text(xi, 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=7.5, color="white", zorder=4)
        n = int(r["n_faces"].iloc[0])
        ax.set_title(f"{title} ({n} faces, {int(r['n_founders'].iloc[0])} founders)", fontsize=8.5,
                     loc="left", color="#0b0b0b")
        ax.set_xticks(x, short)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Cohen's κ with one annotator")
    axes[0].set_ylim(0, 0.8)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")


def write_md(d: pd.DataFrame, s: pd.DataFrame, use: pd.DataFrame) -> None:
    f2, pct = "{:.2f}".format, "{:.0%}".format
    md = ["# Is the model as good as a second human? (B2.9)\n",
          "Round 1 faces labelled independently by two annotators (Jan, Cecilia), four classes. Faces "
          "where either said 'uncertain' are dropped. Existing frozen predictions only; nothing is "
          "fitted or selected. CIs: 95% founder bootstrap (2,000 resamples).\n"]
    for split, title in SPLITS:
        r = d[d["split"] == split]
        b = r.iloc[0]
        md += [f"## {title}: {b.n_faces} faces, {b.n_founders} founders "
               f"({b.n_dropped_uncertain} of {b.n_round1} dropped as uncertain)\n",
               "### Fair yardstick: agreement with ONE annotator\n"]
        one = r[r["kappa_one_human"].notna()]
        t = pd.DataFrame({
            "rater": one["rater"],
            "κ with one human [95% CI]": one.apply(lambda x: f"{x.kappa_one_human:.2f} [{x.kappa_ci_low:.2f}, {x.kappa_ci_high:.2f}]", axis=1),
            "% same label": one["agreement_one_human"].map(pct),
            "κ vs Jan / vs Cecilia": one.apply(lambda x: "" if pd.isna(x.kappa_vs_jan) else f"{x.kappa_vs_jan:.2f} / {x.kappa_vs_cecilia:.2f}", axis=1),
            "Δκ vs human-human [95% CI]": one.apply(lambda x: "" if pd.isna(x.delta_vs_human_human) else f"{x.delta_vs_human_human:+.2f} [{x.delta_ci_low:+.2f}, {x.delta_ci_high:+.2f}]", axis=1)})
        md += [to_md(t) + "\n", "### Against the adjudicated label (inflated for the humans: they agreed it)\n"]
        adj = r[r["kappa_adjudicated"].notna()]
        t = pd.DataFrame({"rater": adj["rater"].str.replace(" (mean of Jan, Cecilia)", "", regex=False)
                          .str.replace(" vs a human", "", regex=False).str.replace(" vs adjudicated", "", regex=False),
                          "κ": adj["kappa_adjudicated"].map(f2), "macro-F1": adj["macro_F1_adjudicated"].map(f2),
                          "accuracy": adj["accuracy_adjudicated"].map(pct)})
        md += [to_md(t) + "\n", "### Faces the humans agreed on vs disagreed on (model accuracy vs adjudicated label)\n"]
        ss = s[s["split"] == split]
        t = pd.DataFrame({"model": ss["model"],
                          "agreed: n, accuracy": ss.apply(lambda x: f"{x.n_agreed}, {x.accuracy_agreed:.0%}", axis=1),
                          "disagreed: n, accuracy": ss.apply(lambda x: f"{x.n_disagreed}, {x.accuracy_disagreed:.0%}", axis=1),
                          "disagreed: sides with a human": ss["sides_with_a_human_disagreed"].map(pct)})
        md += [to_md(t) + "\n", "### How often each rater uses each class\n"]
        u = use[use["split"] == split].drop(columns="split")
        md += [to_md(u.apply(lambda col: col.map(pct)).rename_axis("rater").reset_index()) + "\n"]
    (RES / "human_vs_model.md").write_text("\n".join(md))
    print("\n".join(md))


def main() -> None:
    models = {key: load_model(file, run) for key, _, file, run in MODELS}
    rows, split_rows, uses = [], [], []
    for split, _ in SPLITS:
        r, s, u = analyse(split, models)
        rows += r
        split_rows += s
        uses.append(u)
    d, s = pd.DataFrame(rows), pd.DataFrame(split_rows)
    RES.mkdir(parents=True, exist_ok=True)
    d.to_csv(RES / "human_vs_model.csv", index=False)
    s.to_csv(RES / "human_vs_model_agreement.csv", index=False)
    write_md(d, s, pd.concat(uses))
    plot(d)
    print(f"wrote {RES}/human_vs_model{{.csv,_agreement.csv,.md}} and {FIG}.pdf/.png")


if __name__ == "__main__":
    main()
