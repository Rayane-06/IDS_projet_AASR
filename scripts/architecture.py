"""Figure 13 — schéma de l'architecture de déploiement proposée."""
# Bibliothèque de graphiques
import matplotlib
# Mode « Agg » : dessine dans des fichiers sans ouvrir de fenêtre
matplotlib.use("Agg")
# Interface de tracé
import matplotlib.pyplot as plt
# Formes utilisées : flèches et rectangles aux coins arrondis
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Liste des boîtes du schéma : position (x, y), titre, texte de détail, couleur de fond
BOXES = [  # (x, y, titre, détail, couleur)
    # Point de capture du trafic
    (0.0, 1.0, "Lien surveillé", "cœur / DMZ /\nest-ouest", "#e8e8e8"),
    # Dispositif de copie du trafic
    (1.55, 1.0, "TAP / SPAN", "copie passive\ndu trafic", "#e8e8e8"),
    # Calcul des variables de flux
    (3.1, 1.0, "Extracteur de flux", "30 variables\nidentiques à\nl'entraînement", "#dbe9f6"),
    # File d'attente entre extraction et modèle
    (4.65, 1.0, "File de messages", "Kafka\n(tampon, rejeu)", "#dbe9f6"),
    # Application du modèle
    (6.2, 1.0, "Scoring ML", "LightGBM\nlots de 1 000 flux\nseuil 0,9", "#f6dcdc"),
    # Regroupement des alertes
    (7.75, 1.0, "Agrégation", "par (hôte, famille)\nfenêtre 5 min", "#f6dcdc"),
    # Centre de supervision qui reçoit les alertes
    (9.3, 1.0, "SIEM / SOC", "Wazuh / Elastic\nanalystes", "#ddf0dd"),
    # IDS à signatures en complément
    (3.1, -0.45, "Suricata", "signatures\n(SQLi, XSS…)", "#fff1cc"),
    # Détection sur les postes en complément
    (7.75, -0.45, "EDR postes", "infiltration,\nmouvements latéraux", "#fff1cc"),
    # Cycle de vie du modèle
    (6.2, 2.35, "MLOps", "mode ombre, retour analystes,\nréapprentissage mensuel, dérive (PSI)", "#efe3f5"),
]
# Largeur et hauteur par défaut d'une boîte
W, H = 1.3, 0.95


# Fonction principale : dessine le schéma
def main():
    # Création de la figure
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    # Dictionnaire titre -> (x, y, largeur) de chaque boîte, utilisé pour placer les flèches
    centers = {}
    # Pour chaque boîte
    for x, y, t, d, c in BOXES:
        # Dessin du rectangle arrondi (la boîte MLOps est plus large)
        ax.add_patch(FancyBboxPatch((x, y), W if t != "MLOps" else 2.85, H, boxstyle="round,pad=0.03",
                                    fc=c, ec="#555", lw=1))
        # Largeur réelle de la boîte
        w = W if t != "MLOps" else 2.85
        # Titre en gras, en haut de la boîte
        ax.text(x + w / 2, y + H - 0.2, t, ha="center", va="center", fontsize=9.5, weight="bold")
        # Texte de détail, en bas de la boîte
        ax.text(x + w / 2, y + 0.33, d, ha="center", va="center", fontsize=7.6)
        # Mémorisation de la position de la boîte
        centers[t] = (x, y, w)

    # Fonction interne : dessine une flèche entre deux boîtes désignées par leur titre
    def arrow(a, b, side="h", **kw):
        # Position et largeur des deux boîtes
        xa, ya, wa = centers[a]; xb, yb, wb = centers[b]
        # Flèche horizontale : du bord droit de a au bord gauche de b
        if side == "h":
            # Points de départ (p) et d'arrivée (q)
            p, q = (xa + wa, ya + H / 2), (xb, yb + H / 2)
        # Flèche vers le bas : du bas de a au haut de b
        elif side == "down":
            # Points de départ et d'arrivée
            p, q = (xa + wa / 2, ya), (xb + wb / 2, yb + H)
        # Flèche vers le haut : du haut de a au bas de b
        elif side == "up":
            # Points de départ et d'arrivée
            p, q = (xa + wa / 2, ya + H), (xb + wb / 2, yb)
        # Dessin de la flèche
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333", **kw))

    # Boîtes de la chaîne principale, de gauche à droite
    names = ["Lien surveillé", "TAP / SPAN", "Extracteur de flux", "File de messages", "Scoring ML",
             "Agrégation", "SIEM / SOC"]
    # Pour chaque paire de boîtes consécutives
    for a, b in zip(names, names[1:]):
        # Flèche de l'une à l'autre
        arrow(a, b)
    # Flèche coudée du TAP vers Suricata (le trafic copié est aussi envoyé à Suricata)
    ax.add_patch(FancyArrowPatch((1.55 + W / 2, 1.0), (3.1, -0.45 + H / 2), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#333", connectionstyle="angle,angleA=-90,angleB=180"))
    # Suricata -> SIEM : passe sous la boîte EDR
    # Trait qui descend sous Suricata puis va vers la droite
    ax.plot([3.1 + W / 2, 3.1 + W / 2, 9.3 + W * 0.8], [-0.45, -0.62, -0.62], color="#333", lw=1.2)
    # Flèche finale qui remonte jusqu'au SIEM
    ax.add_patch(FancyArrowPatch((9.3 + W * 0.8, -0.62), (9.3 + W * 0.8, 1.0), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#333"))
    # EDR -> SIEM
    # Flèche coudée de l'EDR vers le SIEM
    ax.add_patch(FancyArrowPatch((7.75 + W, -0.45 + H / 2), (9.3 + W * 0.35, 1.0), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#333", connectionstyle="angle,angleA=0,angleB=-90"))
    # Flèche violette pointillée : les verdicts des analystes remontent vers le MLOps
    ax.add_patch(FancyArrowPatch((9.3 + W / 2, 1.0 + H), (6.2 + 2.85, 2.35 + H / 2), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#7a4f95", ls="--",
                                 connectionstyle="angle,angleA=90,angleB=0"))
    # Flèche violette pointillée : le MLOps livre un nouveau modèle au scoring
    ax.add_patch(FancyArrowPatch((6.2 + 0.6, 2.35), (6.2 + 0.6, 1.0 + H), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.2, color="#7a4f95", ls="--"))
    # Libellé de la flèche des verdicts
    ax.text(10.05, 2.2, "verdicts", fontsize=7.5, color="#7a4f95")
    # Libellé de la flèche du nouveau modèle
    ax.text(5.65, 2.13, "nouveau modèle", fontsize=7.5, color="#7a4f95")
    # Limites du dessin et suppression des axes
    ax.set_xlim(-0.1, 10.7); ax.set_ylim(-0.75, 3.4); ax.axis("off")
    # Titre de la figure
    ax.set_title("Architecture de déploiement proposée (détection passive, hors ligne de production)", fontsize=11)
    # Enregistrement et fermeture
    fig.tight_layout(); fig.savefig("reports/figures/13_architecture.png", dpi=170); plt.close(fig)


# Exécute main() uniquement si le fichier est lancé directement
if __name__ == "__main__":
    # Dessin du schéma
    main()
