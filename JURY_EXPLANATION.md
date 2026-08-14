# Préparation de soutenance — partie Machine Learning

*Chiffres à connaître par cœur : **576 observations**, **6 variables**,
**k = 3**, **silhouette = 0,543**, **99,1 %** de la structure latente
retrouvée, répartition **143 / 195 / 238**.*

---

## Explication en 30 secondes

> « J'ai utilisé un K-Means pour regrouper automatiquement les
> observations de sécurité routière qui se ressemblent. Le modèle
> travaille sur six indicateurs — mortalité, gravité, part de
> blessés graves, part hors agglomération, exposition au parc,
> victimes par accident. Il fait ressortir trois profils : un
> profil urbain avec beaucoup d'accidents mais peu graves, un
> profil intermédiaire, et un profil hors agglomération où les
> accidents sont trois fois plus mortels. Ces profils alimentent
> un tableau de bord Power BI pour aider à repérer les situations
> qui méritent l'attention. »

---

## Explication en 2 minutes

**Le problème.** Les statistiques d'accidents comportent plusieurs
indicateurs. Lus séparément, ils se contredisent : une région peut
avoir beaucoup d'accidents et peu de décès. Je voulais une lecture
d'ensemble.

**Pourquoi un modèle non supervisé.** Il n'existe pas d'étiquette
« zone dangereuse » dans les données : personne ne les a annotées.
Je ne peux donc pas entraîner un modèle supervisé. J'utilise un
algorithme qui découvre lui-même la structure : K-Means.

**Les données.** Les statistiques officielles publiées sont très
agrégées — quelques lignes par an. Ce n'est pas suffisant pour
estimer des centroïdes stables. J'ai donc construit un jeu
**synthétique** de 576 observations (4 ans × 12 mois × 12 régions),
avec une graine fixe, des contraintes de cohérence vérifiées, et
des ordres de grandeur plausibles. **Il est signalé comme
synthétique dans chaque ligne du dataset final.** La chaîne est
prête à basculer sur les fichiers officiels dès qu'ils sont
déposés.

**La préparation.** J'ai calculé six indicateurs dérivés, tous des
taux et des parts. C'est un choix important : si j'avais donné les
volumes bruts, le modèle aurait simplement séparé les grandes
régions des petites. Avec des taux, il sépare des *façons
d'accidenter*.

**La standardisation.** K-Means mesure des distances. Comme mes
variables n'ont pas les mêmes échelles, j'ai appliqué un
StandardScaler pour que chacune pèse autant.

**Le choix de k.** J'ai testé k de 2 à 8, avec la méthode du coude
et le score de silhouette. Le coude est net à 3 et la silhouette y
vaut 0,543. J'ai retenu k = 3, à la fois bien séparé et
présentable.

**Les résultats.** Trois profils, nommés d'après leurs centroïdes
réels : « accidents urbains nombreux, gravité contenue »,
« profil intermédiaire », « gravité élevée hors agglomération ».
Le contraste principal n'est pas le nombre d'accidents mais leur
gravité.

**La validation.** Mon jeu synthétique a été construit autour de
trois archétypes de territoire. Le modèle, qui n'a jamais vu cette
information, les retrouve à 99,1 %. Cela valide la chaîne de
traitement.

**L'usage.** Chaque ligne porte son profil et un niveau de
priorité analytique. Dans Power BI, cela permet de filtrer et de
suivre les situations les plus sévères. Le modèle propose une
lecture, il ne décide pas.

---

## Questions probables du jury

### « Pourquoi K-Means ? »

Parce que le problème est non supervisé — aucune étiquette à
prédire — et que K-Means est le plus explicable des algorithmes de
partitionnement. Devant un décideur, on peut dire : « voici trois
groupes, voici ce qui les distingue ». Avec un modèle plus
sophistiqué, cette justification serait plus difficile.

### « Pourquoi pas un modèle supervisé ? »

Un modèle supervisé a besoin d'une variable cible étiquetée. Nous
n'avons pas de colonne « zone à risque » validée par un expert.
Fabriquer cette étiquette moi-même reviendrait à faire apprendre
au modèle ma propre définition du risque, puis à présenter le
résultat comme une découverte : c'est circulaire.

### « Pourquoi standardiser ? »

Parce que K-Means regroupe selon la distance euclidienne. Mon taux
de mortalité vaut environ 3, ma part hors agglomération environ
35. Sans standardisation, la seconde écraserait la première et les
clusters ne refléteraient qu'une seule variable.

### « Comment avez-vous choisi K ? »

Deux méthodes. La méthode du coude : l'inertie chute fortement
jusqu'à 3 puis stagne. Le score de silhouette : 0,543 à k = 3.
k = 2 obtient 0,597, un peu mieux, mais deux groupes sont trop
grossiers pour l'aide à la décision. J'ai donc retenu k = 3, le
meilleur score dans la plage interprétable 3 à 5.

### « Qu'est-ce qu'un cluster ? »

Un groupe d'observations qui se ressemblent davantage entre elles
qu'avec les observations des autres groupes. Ici, un cluster
rassemble des couples mois × région ayant un profil d'accident
comparable.

### « Que signifie le silhouette score ? »

Pour chaque observation, il compare sa distance moyenne aux
membres de son groupe et sa distance au groupe voisin le plus
proche. Il varie de −1 à +1. Au-dessus de 0,5, la structure est
considérée comme raisonnablement marquée. J'obtiens 0,543.

### « Pourquoi une PCA dans la figure ? »

Uniquement pour voir. Mes observations vivent dans un espace à six
dimensions, impossible à dessiner. La PCA projette en deux
dimensions en conservant le maximum d'information — ici 85,5 % sur
le premier axe. **La PCA ne sert pas à entraîner le modèle** : le
clustering se fait sur les six variables.

### « Est-ce que le modèle prédit les accidents ? »

Non, et c'est important. K-Means décrit une structure dans des
données déjà observées. Il ne dit pas où aura lieu le prochain
accident. Pour de la prédiction, il faudrait un modèle
supervisé, des données historiques fines et une variable cible.

### « Comment le ML aide-t-il réellement à la décision ? »

Il transforme six colonnes de chiffres en trois profils nommés.
Un responsable peut filtrer son tableau de bord sur le profil le
plus sévère, voir quelles périodes et quels territoires y tombent,
et surveiller les basculements d'un profil à l'autre. Le modèle
hiérarchise l'attention ; l'analyse et la décision restent
humaines.

### « Quelles sont les limites ? »

Cinq principales : les données officielles sont trop agrégées ;
ma démonstration repose sur des données synthétiques ; K-Means ne
prédit pas ; les clusters dépendent des variables et de k
choisis ; et K-Means suppose des groupes de forme sphérique.
Enfin, un profil sévère signale une situation à regarder, jamais
une cause.

### « Quelles données sont officielles ? »

Aucune, dans l'exécution présentée — et c'est écrit dans
`DATA_AUDIT.md` comme dans chaque ligne du dataset
(`data_source = synthetic`). Les fichiers NARSA doivent être
déposés dans `data/official/` ; le script d'audit les inspecte
alors automatiquement, sans jamais les modifier.

### « Quelles données sont calculées ? »

Toutes celles préfixées `derived_` : taux de mortalité, taux de
gravité, part des blessés graves, part hors agglomération,
exposition rapportée au parc, victimes par accident, évolution
annuelle. Elles sont calculées à partir des sources, jamais
saisies.

### « Avez-vous utilisé des données synthétiques, et pourquoi ? »

Oui, et je le signale explicitement. Les statistiques publiées
sont agrégées à quelques lignes par an ; entraîner un K-Means
dessus donnerait des centroïdes instables et un score de
silhouette ininterprétable. Plutôt que de forcer un modèle sur des
données qui ne le supportent pas — ce qui aurait été une faute
méthodologique — j'ai construit un jeu synthétique reproductible,
totalement séparé des fichiers officiels, pour démontrer que la
chaîne fonctionne.

### Question piège possible : « Vos données étant simulées avec trois groupes, n'est-il pas normal d'en retrouver trois ? »

Oui, et c'est exactement l'objectif. Ce test valide la **chaîne de
traitement** — préparation, standardisation, choix de k,
clustering — pas une découverte sur la sécurité routière. Si le
modèle n'avait pas retrouvé la structure, cela aurait révélé un
défaut dans mon pipeline. Sur les données réelles, la structure
est inconnue : c'est précisément ce que le modèle chercherait.

---

## Figures à montrer, dans cet ordre

| Figure | Ce qu'elle prouve | Ce que vous dites |
|---|---|---|
| `07_evolution_accidents.png` | analyse descriptive préalable | « d'abord, j'ai regardé les données » |
| `01_elbow_method.png` | k n'a pas été choisi au hasard | « le coude est net à 3 » |
| `02_silhouette_scores.png` | qualité mesurée de la partition | « 0,543 à k = 3 » |
| `03_kmeans_clusters_pca.png` | **la figure principale** | « trois groupes nettement séparés » |
| `04_cluster_profiles_heatmap.png` | justification des noms | « voici pourquoi ce profil s'appelle ainsi » |
| `05_cluster_distribution.png` | poids de chaque profil | « aucun groupe n'est marginal » |
| `06_cluster_centroids.png` | signature de chaque profil | « le contraste porte sur la gravité » |

---

## Trois phrases à ne pas prononcer

- ❌ « Le modèle prédit les accidents. » → il décrit, il ne prédit pas.
- ❌ « Ces chiffres montrent que telle région est dangereuse. » → les données sont synthétiques.
- ❌ « L'algorithme a choisi le nombre de clusters. » → c'est vous, sur la base de deux critères mesurés.
