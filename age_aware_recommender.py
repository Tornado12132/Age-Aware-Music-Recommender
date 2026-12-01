import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import csv

# DONNÉES
# Cette section charge les données du dataset, notamment les profils utilisateurs et leur historique d'écoute.


def load_data():

    profiles = pd.read_csv("userid-profile.tsv", sep="\t")

    listening = pd.read_csv(
        "dataset.gz",
        sep="\t",
        compression="gzip",
        header=None,
        names=[
            "user_id",
            "timestamp",
            "artist_id",
            "artist_name",
            "track_id",
            "track_name"
        ],
        engine="python",
        quoting=csv.QUOTE_NONE,
        on_bad_lines="skip",
        nrows=500000
    )

    return profiles, listening


# PREPROCESSING
# Cette étape nettoie les données utilisateur en conservant uniquement les personnes pour lesquelles l'âge est disponible.


def preprocess_profiles(profiles):

    profiles.columns = ["user_id", "gender", "age", "country", "registered"]

    profiles["age"] = pd.to_numeric(profiles["age"], errors="coerce")

    profiles = profiles.dropna(subset=["age"])

    profiles["age"] = profiles["age"].astype(int)

    return profiles


# MATRCIE UTILISATEURS
# Cette matrice représente les habitudes d'écoute de chaque utilisateur en indiquant combien de fois chaque artiste a été écouté.


def build_user_artist_matrix(listening):

    return pd.crosstab(listening["user_id"], listening["artist_name"])


# COLLABORATIVE FILTERING
# Cette partie calcule la similarité entre utilisateurs afin d'identifier ceux qui ont des comportements musicaux semblables.


def compute_similarity_matrix(user_artist_matrix):

    similarity = cosine_similarity(user_artist_matrix)

    return pd.DataFrame(similarity, index=user_artist_matrix.index, columns=user_artist_matrix.index)


# POIDS D'ÂGE ET DE PAYS
# Cette fonction ajuste la similarité entre utilisateurs en tenant compte de l'âge et du pays,


def apply_age_country_weights(similarity_df, profiles):

    age_dict = profiles.set_index("user_id")["age"].to_dict()

    country_dict = profiles.set_index("user_id")["country"].to_dict()

    for user_a in similarity_df.index:

        if user_a not in age_dict:
            continue

        for user_b in similarity_df.columns:

            if user_b not in age_dict:
                continue

            age_difference = abs(age_dict[user_a] - age_dict[user_b])

            age_weight = 1 / (1 + age_difference / 10)

            country_weight = 1.0

            if country_dict.get(user_a) == country_dict.get(user_b):
                country_weight = 1.20

            similarity_df.loc[user_a, user_b] *= age_weight * country_weight

    return similarity_df


# NOSTALGIE FACTEUR
# Cette fonction calcule un score de nostalgie pour un utilisateur donné et un artiste spécifique, basé sur l'historique d'écoute.

def nostalgia_score(target_user, artist_name, nostalgia_cache):

    count = nostalgia_cache.get((target_user, artist_name), 0)

    return np.log1p(count)


# SCORE FINAL
# Cette fonction combine les scores collaboratifs, d'âge, de pays et de nostalgie pour produire un score final pour chaque artiste recommandé.

def compute_final_score(collaborative_score,nostalgia_factor):

    return (0.85 * collaborative_score + 0.15 * nostalgia_factor)


# SYSTÈME DE RECOMMENDATION
# Cette fonction génère des recommandations d'artistes pour un utilisateur cible en se basant sur les utilisateurs similaires et en intégrant le facteur de nostalgie.target_user, similarity_df, listening, top_neighbors=20, top_recommendations=10

def recommend_artists(target_user,similarity_df,listening,nostalgia_cache,top_neighbors=20,top_recommendations=10):

    if target_user not in similarity_df.index:

        print(f"{target_user} not found.")

        return []


    neighbors = (similarity_df[target_user].sort_values(ascending=False).iloc[1 : top_neighbors + 1])

    neighbor_ids = neighbors.index.tolist()

    already_listened = set(listening[listening["user_id"] == target_user]["artist_name"])

    candidate_artists = listening[listening["user_id"].isin(neighbor_ids)]["artist_name"]

    artist_frequency = candidate_artists.value_counts()

    recommendations = []

    for artist, frequency in artist_frequency.items():

        if artist in already_listened:
            continue

        nostalgia = np.mean([nostalgia_score(user, artist, nostalgia_cache) for user in neighbor_ids[:5]])
        collaborative_score = frequency

        age_factor = 1
        country_factor = 1

        final_score = compute_final_score(collaborative_score, nostalgia)

        recommendations.append((artist, final_score))

    recommendations.sort(key=lambda x: x[1], reverse=True)

    return recommendations[:top_recommendations]



# MODEL EVALUATION

def evaluate_model(user_id,recommendations,test_data,listening):

    real_artists = set(

        test_data[test_data["user_id"] == user_id]["artist_name"])

    predicted_artists = set(artist
        for artist, score in recommendations)

    tp = len(predicted_artists &real_artists)

    fp = len(predicted_artists - real_artists)

    fn = len(real_artists -predicted_artists)

    all_artists = set(listening["artist_name"])

    tn = len(all_artists - predicted_artists - real_artists)

    precision = (tp / (tp + fp) if (tp + fp) > 0 else 0)

    recall = (tp / (tp + fn) if (tp + fn) > 0 else 0)

    f1 = (2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0)

    print("\nMODEL EVALUATION")


    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print("\nConfusion Matrix\n")
    print(
        f"""    Predicted
        Yes      No
        Actual Yes       {tp}      {fn}
        Actual No        {fp}      {tn}
        """)

# MAIN

def main():


    profiles, listening = load_data()

    split_index = int(len(listening) * 0.8)
    train_data = listening.iloc[:split_index]
    test_data = listening.iloc[split_index:]
    profiles = preprocess_profiles(profiles)
    nostalgia_cache = (train_data.groupby(["user_id", "artist_name"]).size().to_dict())

    user_artist_matrix = build_user_artist_matrix(train_data)


    similarity_df = compute_similarity_matrix(user_artist_matrix)


    similarity_df = apply_age_country_weights(similarity_df, profiles)

    # Example 

    test_user = "user_000001"

    print(f"\nRecommendations  {test_user}...")

    recommendations = recommend_artists(target_user=test_user,similarity_df=similarity_df,listening=train_data,nostalgia_cache=nostalgia_cache,top_neighbors=20,top_recommendations=10)

    print("\nRecommendations:\n")

    for rank, (artist, score) in enumerate(recommendations, start=1):

        print(f"{rank}. " f"{artist} " f"(Score: {score:.2f})")

    evaluate_model(test_user,recommendations,test_data,listening)


if __name__ == "__main__":
    main()
