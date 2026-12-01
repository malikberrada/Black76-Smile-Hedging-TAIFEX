# Modèle, optimisation et critères d’évaluation

## Loi du futures

Le futures est une martingale sous la mesure monétaire \(Q\). Le régime initial dure jusqu’au premier événement \(\tau\) d’intensité \(\lambda\), indépendant des bruits browniens. La volatilité passe alors de \(\sigma_0\) à \(\sigma_1\) et reste à ce niveau jusqu’à l’échéance de la coupe.

En mode lognormal, la dynamique pré-choc est \(dF/F=-\lambda j\,dt+\sigma_0\,dW\). Au choc, \(F_\tau=F_{\tau-}(1+j)\), avec \(j>-1\). Après le choc, \(dF/F=\sigma_1\,dW\). La version arithmétique utilise \(dF=-\lambda J\,dt+\sigma_0\,dW\), un saut absolu \(J\), puis \(dF=\sigma_1\,dW\). Les dérives compensent l’espérance de saut. Le processus arithmétique peut traverser zéro. Le processus lognormal conserve la positivité de l’indice.

À horizon \(T\), la branche sans choc a une masse \(e^{-\lambda T}\). Les branches avec choc à \(s<T\) ont une densité \(\lambda e^{-\lambda s}ds\). À taux déterministes, le forward conditionnel après un choc à \(s\) vaut \(F_0e^{-\lambda js}(1+j)\) en mode lognormal et \(F_0-\lambda Js+J\) en mode arithmétique. Pour la branche sans choc, on retire le facteur ou le terme de saut et on prend \(s=T\). La variance intégrée est \(\sigma_0^2s+\sigma_1^2(T-s)\). Le moteur applique Black ou Bachelier dans chaque branche et intègre sur \(s\) par Gauss–Legendre à 12 nœuds. Les masses positives donnent des prix monotones et convexes en strike. L’audit recalcule tous les prix de test à 64 nœuds dans une seconde implémentation.

L’événement peut faire baisser le cours et augmenter la volatilité simultanément. Entre événements, la volatilité du régime reste constante. La version à saut de prix nul conserve la transition aléatoire de volatilité. Les vanilles d’une séance ne permettent pas d’interpréter l’intensité ajustée comme une fréquence physique de krach. Les paramètres sont estimés séparément par séance et par échéance. La cohérence dynamique et l’absence d’arbitrage calendaire entre ces calibrations demanderaient des contraintes entre échéances.

## Taux et date de paiement

Le facteur de taux satisfait \(dx_t=-a x_t\,dt+\eta\,dW^r_t\), avec \(x_0=0\) et \(d\langle W,W^r\rangle_t=\rho\,dt\). Une composante déterministe du taux court ajuste la courbe initiale \(P(0,t)=e^{-rt}\). Posons \(B_a(t)=(1-e^{-at})/a\), \(G_a(t)=\int_0^t B_a(u)du\) et \(H_a(t)=\int_0^t B_a(u)^2du\). L’intégrale du décalage déterministe depuis zéro vaut \(rt+\eta^2H_a(t)/2\). Le code évalue les limites pour \(a=0\) par continuité.

Pour une branche comportant une durée \(s\) au régime initial, le changement vers la mesure de paiement \(Q^T\) fait intervenir

\[
c(s)=\rho\eta\{\sigma_0[G_a(T)-G_a(T-s)]+\sigma_1 G_a(T-s)\}.
\]

La moyenne conditionnelle est multipliée par \(e^{-c(s)}\) dans le cas lognormal ou diminuée de \(c(s)\) dans le cas normal. Les poids de choc restent les mêmes puisque le temps du choc est indépendant du facteur de taux. La somme pondérée des moyennes ajustées donne le forward de paiement \(E^{Q^T}[F_T]\), tandis que le cours du futures vérifie \(F_0=E^Q[F_T]\). Le prix européen est \(P(0,T)E^{Q^T}[(\epsilon(F_T-K))^+]\), où \(\epsilon=1\) pour un call et \(-1\) pour un put.

`--underlying forward` désigne le forward portant sur ce même \(F_T\) et payé à \(T\). Le moteur inverse la relation par homogénéité en mode lognormal et par translation en mode normal. Le modèle suppose le règlement continu des variations du futures et une prime d’option versée au départ. Une option elle-même margée comme un futures, une livraison spot distincte ou une autre convention de collatéral demandent leur propre flux de règlement. Sur TXO, le benchmark utilise un forward de parité et un taux fixe annuel continu de 2 %, commun à tous les modèles et réglable avec `--rate`.

## Couverture

À taux déterministes, notons \(V_0\) le prix européen pré-choc, \(V_1(F+h)\) la valeur immédiatement après choc, \(b\) le coefficient de diffusion en unités de prix et \(h\) la variation du futures au choc. La projection locale de la variation de l’option sur celle du futures donne

\[
H=\frac{b^2\,\partial_F V_0+\lambda h[V_1(F+h)-V_0(F)]}{b^2+\lambda h^2}.
\]

Pour la loi lognormale, \(b=F\sigma_0\) et \(h=Fj\). Pour la loi arithmétique, \(b=\sigma_0\) et \(h=J\). Ce ratio minimise instantanément la variance sous la dynamique de prix choisie. Le test historique en mesure la réalisation sur les mouvements observés.

Pour un contrat de test coté en \(t\), on lit sa cotation à la séance suivante \(u\) et les deux marques du futures TX mensuel de même échéance. Avec \(M\) le milieu de fourchette de l’option et \(L\) celui du futures, le résultat vaut \(M_u-e^{r(u-t)}M_t-H_t(L_u-L_t)\). La durée est en ACT/365. Il faut des marques aux deux dates et un intervalle d’au plus sept jours calendaires dans une même période. On conserve le même call ou put même s’il traverse la monnaie. L’échéance zéro est exclue. Les points sont exprimés par unité d’indice. La quantité de contrats TX par option TXO est \(H/4\), les multiplicateurs étant de 200 et 50 TWD par point. [Contrat TX](https://www.taifex.com.tw/enl/eng2/tX) · [Contrat TXO](https://www.taifex.com.tw/enl/eng2/tXO)

La variante empirique utilise \(H+\beta\,\mathrm{Vega}/L_t\). Le véga du modèle est la dérivée selon \(\sigma_0\) à ratio \(\sigma_1/\sigma_0\), saut et intensité constants. Avant chaque couverture, \(\beta\) minimise les écarts quadratiques sur les contrats d’apprentissage des dix derniers intervalles éligibles déjà terminés, avec \(-5\le\beta\le5\). On commence à zéro et il faut quatre intervalles utilisables pour activer l’estimation. Les historiques repartent à zéro à chaque période. Les strikes réservés restent exclus de cette régression à toutes les dates. La même procédure est appliquée au véga de Black 76.

### Couverture V2 et ratio théorique à une séance

À la clôture, la règle optimisée combine deux ratios avec un même poids pour les strikes d’une échéance. Le premier, \(H_Q\), minimise la variance du résultat de couverture sous la loi lognormale à un choc calibrée sur la coupe courante. Le second, \(H_E\), corrige le delta implicite en fonction des variations observées historiquement sur TXO et TX. Pour construire \(H_Q\), le moteur prend un horizon de modèle \(h=\min(1/252,T)\) connu à l’entrée. Les taux sont déterministes. Par la propriété de tour, en notant \(g(F_T)=(\epsilon(F_T-K))^+\),

\[
H_Q=e^{-r(T-h)}
\frac{\operatorname{Cov}^{Q}(g(F_T),F_h)}{\operatorname{Var}^{Q}(F_h)}.
\]

Le forward de parité sert de niveau initial au modèle. L’instrument de couverture historique est le future coté. Le risque de base entre ces deux niveaux entre donc dans l’erreur mesurée. La variation de financement utilise la durée calendaire réellement écoulée jusqu’à la séance suivante.

Conditionnellement à un temps de choc \(s\), on pose \(v_h=\sigma_0^2\min(h,s)+\sigma_1^2(h-\min(h,s))\) et \(v_T=\sigma_0^2s+\sigma_1^2(T-s)\). Les moyennes conditionnelles de \(F_h/F_0,F_T/F_0\) sont \(m_h,m_T\). Elles incluent la dérive compensatrice jusqu’au premier choc et le facteur \(1+j\) si le choc a déjà eu lieu. Si \(b(m)\) désigne le prix Black non actualisé de forward \(m\), de strike \(K/F_0\) et d’écart-type \(\sqrt{v_T}\), le terme de covariance normalisé est \(m_h b(m_T e^{v_h})-b(m_T)\). Le terme de variance est \(m_h^2(e^{v_h}-1)+(m_h-1)^2\). On intègre chaque terme sur l’atome sans événement et sur les deux intervalles \([0,h]\) et \([h,T]\), chacun à 12 nœuds de Gauss–Legendre. Cette séparation traite la discontinuité lorsque le choc survient avant le rééquilibrage. Le code C++ et le noyau CUDA partagent les mêmes fonctions en double précision.

Pour \(H_E\), le moteur inverse le prix **modélisé** de chaque strike pour obtenir l’écart-type implicite de Black. Avec \(\Delta_{\rm IV}\) le delta Black correspondant, \(v=D\phi(d_1)\), \(\sigma_B\) la volatilité Black ajustée à la coupe et \(T\) en années, le ratio vaut

\[
H_E=\Delta_{\rm IV}+v\,\operatorname{clip}\!\left(b_0+b_T\log(T/0{,}10)+b_\sigma\log(\sigma_B/0{,}25),-1,1\right).
\]

Pour chaque observation d’apprentissage, posons \(R=(L_u-L_t)/L_t\), \(Y=(M_u-e^{r(u-t)}M_t)/L_t\). On ajuste \(Y-\Delta_{\rm IV}R\) sur \(vR(1,\log(T/0{,}10),\log(\sigma_B/0{,}25))\). Les sommes de chaque mois sont normalisées par la somme des erreurs Black normalisées au carré. Chaque mois pèse autant dans l’objectif. La pénalité ridge vaut 5 % de la diagonale des équations normales. Les trois coefficients estimés sont \((-0{,}093944,\;0{,}037728,\;-0{,}065304)\).

Pour initialiser le poids, on réestime ces coefficients neuf fois, en omettant un mois entier à chaque fois. Sur chaque mois omis, on utilise la correction linéaire, avant bornage, pour calculer \(x=(H_Q-H_E)R\) et \(y=Y-H_ER\). Chaque date de départ fournit la moyenne de \(x^2\) et celle de \(xy\) sur ses contrats. Le ratio des sommes sur toutes les dates vaut 0,08176. Sa variance jackknife par mois vaut 0,03286. Une moyenne pondérée entre ce ratio et 0,5, avec variance de référence \(1/12\), donne le poids initial \(w_0=0{,}20003\). L’information moyenne par séance vaut \(I=2{,}50059\times10^{-6}\).

À chaque nouvelle clôture, \(A_e,B_e\) accumulent, par échéance, les moyennes d’apprentissage de \(x^2,xy\) des intervalles déjà terminés. On utilise ici \(H_E\) borné. La demi-vie est de dix séances régulières. En l’absence de transition éligible, l’historique vieillit d’une séance. Les historiques commencent à zéro au début de chaque fenêtre et après une interruption supérieure à sept jours calendaires. La position prise à la clôture vaut

\[
w_{e,t}=\operatorname{clip}\!\left(\frac{20I w_0+B_e}{20I+A_e},0,1\right),\qquad
H_t=H_E+w_{e,t}(H_Q-H_E).
\]

Les positions sont émises dès qu’une option du panel et le future de même échéance sont disponibles, y compris à la dernière clôture. Seule l’évaluation du résultat réalisé requiert une marque ultérieure. Les tests perturbent les cotations réservées, retirent les séances futures et vérifient la remise à zéro et la date de fin de l’apprentissage. Le fichier `hedging_by_day.csv` permet de regrouper toutes les options exposées à une même variation du future. Le retrait successif de chaque date mesure la sensibilité du résultat historique. Les durées de 10 et 20 séances sont des paramètres de conception communs aux cinq fenêtres.

### Couverture V3 sur options TXO

Les pertes de mai 2025 et septembre 2026 avec V2 étaient connues pendant la conception de V3. Les deux mois calendaires qui les suivent, juin 2025 et octobre 2026, ont été réservés avant l’estimation de V3. Les cotations de ces deux fenêtres ont été téléchargées après fixation de la règle, des coefficients, des filtres et de la métrique. L’empreinte du manifeste complet a été communiquée au moment du gel. Les entrées de `reference/hedge_freeze_v3.json` permettent de vérifier l’identité des fichiers utilisés. Le test est rétrospectif et mesure la RMSE séparément dans chacun des deux mois.

Le point de départ est le delta Black \(\Delta_I\) obtenu en inversant le **prix calibré** au strike. Le calcul du forward et l’ajustement de la coupe utilisent les strikes d’apprentissage. Soient \(D\) le facteur d’actualisation, \(d_1\) la valeur issue de cette inversion, \(v=D\phi(d_1)\), \(\sigma_B\) la volatilité Black unique de la coupe et \(H_Q\) le ratio de covariance à une séance défini plus haut. Le poids de stress est \(g=\operatorname{clip}((\sigma_B-0{,}20)/0{,}20,0,1)\).

La tendance récente \(m\) est propre au future TX de chaque échéance. Chaque rendement logarithmique observé entre deux clôtures est divisé par \(\sigma_{B,t-1}\sqrt{\Delta t}\), avec \(\Delta t\) en ACT/365, puis borné entre −4 et 4. Les rendements sont pondérés avec une demi-vie de cinq séances et une unité de régularisation au dénominateur. Plus précisément, après décroissance des sommes passées, un rendement valide augmente le numérateur de sa valeur et la masse de un. À chaque clôture, \(m=\operatorname{clip}(\mathrm{numérateur}/(1+\mathrm{masse}),-2,2)\). La marge de un reste fixe. Une séance sans les deux marques du future ou sans volatilité antérieure contribue uniquement à la décroissance.

La position préliminaire vaut \(H_0=\Delta_I+f^\top b\), avec

\[
 f=\left(v,\;v\log(\sigma_B/0{,}25),\;v\operatorname{clip}(d_1,-3,3),\;vm,\;g(H_Q-\Delta_I)\right).
\]

Les cinq coefficients proviennent de **20 578 transitions de strikes d’apprentissage**, sur **495 dates** réparties entre mars 2020, juin 2022 et les 24 mois consécutifs de novembre 2022 à octobre 2024. Pour chaque mois \(j\), soit \(R=\Delta L/L_t\) le rendement simple du TX et \(Y=(M_u-e^{r\Delta t}M_t)/L_t\). On divise \(\sum (Y-(\Delta_I+f^\top b)R)^2\) par \(\sum(Y-\Delta_B R)^2\) pour former \(L_j(b)\). Cette normalisation donne un poids comparable aux périodes qui diffèrent en volatilité et en niveau d’indice. La fonction minimisée est

\[
 \frac{1}{6}\log\!\left(\frac{1}{J}\sum_{j=1}^{J}e^{6L_j(b)}\right)
 +0{,}20\,b^\top\operatorname{diag}(\overline A)b .
\]

Ici \(\overline A\) désigne la matrice moyenne des produits des \(fR\), avec la même normalisation mensuelle. La moyenne exponentielle augmente l’importance des mois dont l’erreur relative est forte. Le programme résout ce problème convexe par Newton avec gradient et hessienne analytiques et recherche du pas. Le profil livré donne \(b=(-0{,}006340,-0{,}060398,0{,}038056,0{,}086593,0{,}033510)\).

Une correction propre à l’échéance utilise ensuite \(a=g(H_Q-H_0)R\) et \(c=Y-H_0R\). Les moyennes de \(a^2\) et \(ac\) sur les **strikes d’apprentissage** des intervalles déjà terminés alimentent \(A_e,B_e\), avec demi-vie de dix séances. Avec \(I\) la moyenne historique, à poids égal par date, des \([g(H_Q-\Delta_I)R]^2\), on obtient

\[
 w=\operatorname{clip}\!\left(\frac{B_e}{20I+A_e},0,1\right),\qquad
 H_{\mathrm{V3}}=H_0+w\,g(H_Q-H_0).
\]

Chaque fenêtre commence avec une tendance et des sommes d’adaptation nulles. Une interruption supérieure à sept jours calendaires les réinitialise. À la clôture, la position requiert la marque courante du future de même échéance. L’erreur réalisée exige en plus les marques de la séance suivante. Les sorties incluent les positions de la dernière clôture. Le cours du TX, les marques d’apprentissage et les paramètres effectivement disponibles à la date de décision déterminent la position. Le taux de référence reste 2 % et les résultats sont exprimés en points d’indice, avant frais.

## Affectation au test et calibration

1. On conserve la séance régulière, les échéances à 1–75 jours calendaires, des bids strictement positifs, des asks supérieurs ou égaux au bid et une largeur de fourchette au plus égale à 40 % du milieu. Les échéances proviennent du calendrier officiel de règlement ou du champ date de contrat. Les niveaux de règlement ne servent pas à l’estimation des paramètres.
2. L’affectation utilise les quatre premiers octets du SHA-256 de la chaîne ASCII `BB76-v1|AAAA-MM-JJ|strike`, où la date est l’échéance. On les interprète comme un entier non signé big-endian modulo quatre. Le reste zéro réserve le strike pour les deux sens et pour toutes les séances. Les strikes de ces TXO sont entiers.
3. Le forward de parité est la médiane des \(K+(C-P)/D\) des neuf paires d’apprentissage de fourchette cumulée la plus étroite, ou de toutes s’il en reste entre cinq et huit. On choisit le put si \(K<F\), le call sinon, avec \(|\log(K/F)|\le0,15\). Il faut au moins douze strikes d’apprentissage, dont trois par aile.
4. Chaque modèle minimise les écarts quadratiques de prix contre les milieux en points des contrats d’apprentissage. Black 76 ajuste une volatilité par séance et par échéance. Le moteur repère son meilleur intervalle sur 65 points log-espacés entre 0,001 et 4, puis le raffine. L’extension explore 192 points de Halton, conserve trois départs distincts et effectue 28 tours de recherche par coordonnées. La volatilité de base varie de 0,15 à 1,8 fois celle de Black et le ratio de stress de 1 à 5. Le saut varie de −4 à 1,5 écarts-types Black à l’horizon, avec bornes absolues de −0,85 et 0,65. Le domaine de calibration couvre \(0\le\lambda T\le2,5\). Le pricer autonome accepte \(\lambda T\le8\).
5. La version à saut de prix nul est recalibrée avec le même budget d’exploration et le même objectif. La sélection finale conserve le meilleur coût d’apprentissage rencontré, y compris ceux des deux modèles emboîtés. La recherche multi-départ ne certifie pas l’optimum global.
6. Le test de prix évalue des strikes réservés de la même séance. La couverture utilise uniquement l’information disponible quand la position est constituée, puis une marque à la séance suivante. Chaque comparaison utilise des contrats communs. La RMSE globale est la racine de la moyenne de tous les écarts au carré.

## Exercice américain et calcul parallèle

La simulation tire un temps de choc exponentiel à l’intérieur d’un pas et des incréments gaussiens intégrés du futures et du taux court. L’état de taux, l’intégrale de taux sur le pas et le bruit du futures sont simulés avec leur covariance, y compris quand le choc découpe le pas. Philox4x32-10 sépare chaque trajectoire par compteur.

L’exercice compare la valeur intrinsèque à la continuation estimée sur les trajectoires dans la monnaie, séparément dans chaque régime. La régression utilise une constante, le prix centré au strike jusqu’au degré trois, le facteur de taux jusqu’au degré deux et leur terme croisé. Une régularisation stabilise le système. La règle Longstaff–Schwartz, l’exercice immédiat et la conservation jusqu’à l’échéance sont comparés sur un deuxième jeu indépendant. La sélection de la règle Longstaff–Schwartz demande que la borne inférieure estimative à 95 % de son avantage dépasse les deux règles de référence. Un troisième jeu indépendant valorise la règle retenue. Le payoff européen sert de variable de contrôle avec coefficient estimé sur l’apprentissage. L’erreur standard de valorisation porte sur une règle fixée et une grille d’exercice donnée. [Longstaff et Schwartz, 2001](https://doi.org/10.1093/rfs/14.1.113)

Le noyau CUDA de calibration traite jusqu’à 128 couples séance–échéance par lot. Chaque bloc calcule la perte d’un candidat. Les threads partagent les branches de quadrature et réduisent les résidus. Les cotations, les indices et les caractéristiques de chaque coupe restent sur le GPU pendant le raffinement. Le noyau de trajectoires attribue une trajectoire par thread et écrit par date pour regrouper les accès mémoire. Les états sont produits par blocs de 2 048 trajectoires. Les régressions d’exercice et la sélection de la règle s’exécutent en C++. OpenMP parallélise les candidats et les trajectoires sur CPU. Les noyaux sont compilés en avance et évaluent les prix en double précision.
