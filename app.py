import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="Pilotage hôtelier", page_icon="🏨", layout="wide")
st.title("Pilotage des réservations — Lisbonne & Algarve")
st.caption("Indicateurs de gestion et aide à la détection des risques d’annulation")

@st.cache_data
def charger_donnees():
    df = pd.read_csv("reservations_hotels_propres.csv")
    df["enfants"] = df["enfants"].fillna(0)
    df = df[df["prix_nuit"] >= 0].copy()
    df["ca"] = df["nuits"] * df["prix_nuit"]
    return df

df = charger_donnees()

st.sidebar.header("Filtres")
hotels = st.sidebar.multiselect("Hôtel", sorted(df["hotel"].unique()), default=sorted(df["hotel"].unique()))
annees = st.sidebar.multiselect("Année d’arrivée", sorted(df["annee"].unique()), default=sorted(df["annee"].unique()))
vue = df[df["hotel"].isin(hotels) & df["annee"].isin(annees)].copy()

if vue.empty:
    st.warning("Aucune réservation ne correspond aux filtres.")
    st.stop()

total = len(vue)
taux = vue["annulee"].mean()
sejours = vue[vue["annulee"] == 0]
annulees = vue[vue["annulee"] == 1]
ca_realise = sejours["ca"].sum()
nuits_vendues = sejours["nuits"].sum()
prix_moyen = ca_realise / nuits_vendues if nuits_vendues else 0
ca_annule = annulees["ca"].sum()

st.subheader("Indicateurs clés")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Réservations", f"{total:,}".replace(",", " "))
c2.metric("Taux d’annulation", f"{taux:.1%}")
c3.metric("CA réalisé", f"{ca_realise:,.0f} €".replace(",", " "))
c4.metric("Nuits vendues", f"{nuits_vendues:,.0f}".replace(",", " "))
c5.metric("Prix moyen / nuit", f"{prix_moyen:,.2f} €".replace(",", " "))

st.metric("CA théorique des réservations annulées", f"{ca_annule:,.0f} €".replace(",", " "),
          help="Montant calculé sur les nuits et le prix prévus. Ce n’est pas nécessairement une perte définitive : la chambre a pu être revendue.")

st.subheader("Évolution mensuelle du chiffre d’affaires réalisé")
vue["periode"] = pd.to_datetime(vue["date_arrivee"]).dt.to_period("M").astype(str)
vue["CA réalisé"] = np.where(vue["annulee"] == 0, vue["ca"], 0)
mensuel = vue.groupby("periode", as_index=False)["CA réalisé"].sum().sort_values("periode")
st.line_chart(mensuel.set_index("periode")["CA réalisé"])

gauche, droite = st.columns(2)
with gauche:
    st.subheader("Taux d’annulation par hôtel")
    par_hotel = vue.groupby("hotel")["annulee"].mean().mul(100)
    st.bar_chart(par_hotel)
with droite:
    st.subheader("Taux d’annulation par segment")
    par_segment = vue.groupby("segment")["annulee"].mean().mul(100).sort_values(ascending=False)
    st.bar_chart(par_segment)

st.subheader("Réservations : facteurs associés aux annulations")
depot = vue.groupby("depot")["annulee"].mean().mul(100).sort_values(ascending=False)
st.bar_chart(depot)
st.caption("Ces comparaisons sont descriptives : elles montrent des associations et ne prouvent pas une causalité.")

st.divider()
st.header("Évaluer le risque d’annulation d’une réservation")
st.write("Saisissez les informations disponibles au moment de la réservation. Le score est une aide à la décision, pas une certitude.")

num_cols = ["annee", "mois", "delai_reservation", "nuits", "adultes", "enfants",
            "client_habitue", "annulations_precedentes", "prix_nuit", "demandes_speciales"]
cat_cols = ["hotel", "segment", "type_client", "depot"]
features = num_cols + cat_cols

@st.cache_resource
def entrainer_modele(data):
    X = pd.get_dummies(data[features], columns=cat_cols, dtype=int)
    y = data["annulee"].astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    model.fit(X, y)
    return model, X.columns.tolist()

modele, colonnes_modele = entrainer_modele(df)

with st.form("form_reservation"):
    a, b, c = st.columns(3)
    with a:
        hotel = st.selectbox("Hôtel", sorted(df["hotel"].unique()))
        annee = st.number_input("Année d’arrivée", min_value=2015, max_value=2035, value=2017)
        mois = st.selectbox("Mois d’arrivée", list(range(1, 13)), index=6)
        delai = st.number_input("Délai de réservation (jours)", min_value=0, max_value=1500, value=60)
    with b:
        nuits = st.number_input("Nombre de nuits", min_value=0, max_value=365, value=3)
        adultes = st.number_input("Nombre d’adultes", min_value=0, max_value=60, value=2)
        enfants = st.number_input("Nombre d’enfants", min_value=0, max_value=20, value=0)
        prix = st.number_input("Prix moyen par nuit (€)", min_value=0.0, max_value=10000.0, value=100.0)
    with c:
        segment = st.selectbox("Segment", sorted(df["segment"].unique()))
        type_client = st.selectbox("Type de client", sorted(df["type_client"].unique()))
        depot = st.selectbox("Dépôt", sorted(df["depot"].unique()))
        habitue = st.selectbox("Client habituel ?", [0, 1], format_func=lambda x: "Oui" if x else "Non")
    annulations_prec = st.number_input("Annulations précédentes", min_value=0, max_value=100, value=0)
    demandes = st.number_input("Demandes spéciales", min_value=0, max_value=20, value=0)
    seuil = st.slider("Seuil d’alerte", min_value=0.10, max_value=0.90, value=0.60, step=0.05)
    submitted = st.form_submit_button("Évaluer le risque")

if submitted:
    entree = pd.DataFrame([{
        "annee": annee, "mois": mois, "delai_reservation": delai, "nuits": nuits,
        "adultes": adultes, "enfants": enfants, "client_habitue": habitue,
        "annulations_precedentes": annulations_prec, "prix_nuit": prix,
        "demandes_speciales": demandes, "hotel": hotel, "segment": segment,
        "type_client": type_client, "depot": depot
    }])
    entree = pd.get_dummies(entree, columns=cat_cols, dtype=int).reindex(columns=colonnes_modele, fill_value=0)
    proba = modele.predict_proba(entree)[0, 1]
    st.metric("Probabilité estimée d’annulation", f"{proba:.1%}")
    if proba >= seuil:
        st.warning("Alerte : cette réservation dépasse le seuil choisi. Une vérification humaine est recommandée.")
    else:
        st.success("Le score est inférieur au seuil d’alerte.")
    st.caption("Le modèle est entraîné sur l’historique fourni (2015–2017). Les résultats doivent être réévalués avant un usage opérationnel sur des périodes récentes. Ne pas déclencher de surréservation automatiquement.")

st.divider()
st.caption("Source : fichier de réservations fourni dans le cadre du TD CGAO. Les données ont été préparées en remplaçant les 4 valeurs manquantes d’enfants par 0 et en retirant l’unique prix de nuit négatif.")
