"""Figure 13 — schéma de l'architecture de déploiement proposée."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BOXES = [  # (x, y, titre, détail, couleur)
    (0.0, 1.0, "Lien surveillé", "cœur / DMZ /\nest-ouest", "#e8e8e8"),
    (1.55, 1.0, "TAP / SPAN", "copie passive\ndu trafic", "#e8e8e8"),
    (3.1, 1.0, "Extracteur de flux", "30 variables\nidentiques à\nl'entraînement", "#dbe9f6"),
    (4.65, 1.0, "File de messages", "Kafka\n(tampon, rejeu)", "#dbe9f6"),
    (6.2, 1.0, "Scoring ML", "LightGBM\nlots de 1 000 flux\nseuil 0,9", "#f6dcdc"),
    (7.75, 1.0, "Agrégation", "par (hôte, famille)\nfenêtre 5 min", "#f6dcdc"),
    (9.3, 1.0, "SIEM / SOC", "Wazuh / Elastic\nanalystes", "#ddf0dd"),
    (3.1, -0.45, "Suricata", "signatures\n(SQLi, XSS…)", "#fff1cc"),
    (7.75, -0.45, "EDR postes", "infiltration,\nmouvements latéraux", "#fff1cc"),
    (6.2, 2.35, "MLOps", "mode ombre, retour analystes,\nréapprentissage mensuel, dérive (PSI)", "#efe3f5"),
]
W, H = 1.3, 0.95


def main():
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    centers = {}
    for x, y, t, d, c in BOXES:
        ax.add_patch(FancyBboxPatch((x, y), W if t != "MLOps" else 2.85, H, boxstyle="round,pad=0.03",
                                    fc=c, ec="#555", lw=1))
        w = W if t != "MLOps" else 2.85
        ax.text(x + w / 2, y + H - 0.2, t, ha="center", va="center", fontsize=9.5, weight="bold")
        ax.text(x + w / 2, y + 0.33, d, ha="center", va="center", fontsize=7.6)
        centers[t] = (x, y, w)

    def arrow(a, b, side="h", **kw):
        xa, ya, wa = centers[a]; xb, yb, wb = centers[b]
        if side == "h":
            p, q = (xa + wa, ya + H / 2), (xb, yb + H / 2)
        elif side == "down":
            p, q = (xa + wa / 2, ya), (xb + wb / 2, yb + H)
        elif side == "up":
            p, q = (xa + wa / 2, ya + H), (xb + wb / 2, yb)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333", **kw))

    names = ["Lien surveillé", "TAP / SPAN", "Extracteur de flux", "File de messages", "Scoring ML",
             "Agrégation", "SIEM / SOC"]
    for a, b in zip(names, names[1:]):
        arrow(a, b)
    ax.add_patch(FancyArrowPatch((1.55 + W / 2, 1.0), (3.1, -0.45 + H / 2), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#333", connectionstyle="angle,angleA=-90,angleB=180"))
    # Suricata -> SIEM : passe sous la boîte EDR
    ax.plot([3.1 + W / 2, 3.1 + W / 2, 9.3 + W * 0.8], [-0.45, -0.62, -0.62], color="#333", lw=1.2)
    ax.add_patch(FancyArrowPatch((9.3 + W * 0.8, -0.62), (9.3 + W * 0.8, 1.0), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#333"))
    # EDR -> SIEM
    ax.add_patch(FancyArrowPatch((7.75 + W, -0.45 + H / 2), (9.3 + W * 0.35, 1.0), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#333", connectionstyle="angle,angleA=0,angleB=-90"))
    ax.add_patch(FancyArrowPatch((9.3 + W / 2, 1.0 + H), (6.2 + 2.85, 2.35 + H / 2), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#7a4f95", ls="--",
                                 connectionstyle="angle,angleA=90,angleB=0"))
    ax.add_patch(FancyArrowPatch((6.2 + 0.6, 2.35), (6.2 + 0.6, 1.0 + H), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#7a4f95", ls="--"))
    ax.text(10.05, 2.2, "verdicts", fontsize=7.5, color="#7a4f95")
    ax.text(5.65, 2.13, "nouveau modèle", fontsize=7.5, color="#7a4f95")
    ax.set_xlim(-0.1, 10.7); ax.set_ylim(-0.75, 3.4); ax.axis("off")
    ax.set_title("Architecture de déploiement proposée (détection passive, hors ligne de production)", fontsize=11)
    fig.tight_layout(); fig.savefig("reports/figures/13_architecture.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
