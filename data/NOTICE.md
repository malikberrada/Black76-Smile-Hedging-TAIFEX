# Données TAIFEX

La Taiwan Futures Exchange (TAIFEX) publie les cotations quotidiennes des options sur l’indice TAIEX (TXO), des futures sur le même indice (TX), ainsi que les dates de règlement. Le portail gouvernemental taïwanais répertorie les deux jeux de cours au titre de l’Open Government Data License, version 1.0. Il identifie le Securities and Futures Bureau de la Financial Supervisory Commission comme organisme fournisseur. [Options](https://data.gov.tw/en/datasets/11320) · [Futures](https://data.gov.tw/en/datasets/11319) · [Licence des données](https://data.gov.tw/en/license)

Les exports datés viennent des pages historiques de la bourse. Pour les périodes où la date d’échéance manque dans les CSV, le moteur utilise les correspondances entre série et date du calendrier officiel. [Historique des options](https://www.taifex.com.tw/enl/eng3/optDailyMarketView) · [Historique des futures](https://www.taifex.com.tw/enl/eng3/futDailyMarketView) · [Calendrier de règlement](https://www.taifex.com.tw/enl/eng5/optIndxFSP)

Les ZIP du dépôt regroupent des projections de ces sources, préparées pour cette étude. Elles conservent le produit, la séance, la date, la série, le strike, le sens call/put, les derniers bid/ask et la date du contrat lorsqu’elle est renseignée. Les calendriers sont réduits aux couples série/échéance. Les mesures et les modèles du dépôt sont ceux de l’étude.

Pour obtenir les URL exactes et télécharger les fichiers officiels depuis la racine du dépôt :

```bash
python3 -m scripts.fetch_taifex --sample reserved --list
python3 -m scripts.fetch_taifex --sample reserved --cache cache/taifex
```

Le manifeste de chaque échantillon donne l’URL de chaque source et l’empreinte contrôlée. Pour les cours, elle porte sur les octets du CSV téléchargé. Pour les calendriers, elle porte sur les séries et dates triées, afin qu’un changement de présentation HTML reste sans effet. Le champ `raw_sha256` du manifeste conserve également l’empreinte historique de la réponse. Chaque `snapshot.json` identifie les CSV de l’étude et l’archive compacte correspondante. Le mode `bundled` du moteur vérifie l’archive et ses membres. Les commandes proposées pour les fichiers officiels utilisent la vérification stricte des empreintes. [Commandes par échantillon](../README.md#télécharger-les-données-de-chaque-expérience)
