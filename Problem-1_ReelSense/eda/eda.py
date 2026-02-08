import matplotlib.pyplot as plt
import seaborn as sns


def rating_distribution(ratings):
    plt.figure()
    sns.histplot(ratings["rating"], bins=10)
    plt.title("Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.show()


def user_activity(ratings):
    activity = ratings.groupby("userId").size()
    plt.figure()
    sns.histplot(activity, bins=30)
    plt.title("User Activity Distribution")
    plt.xlabel("Ratings per User")
    plt.ylabel("Count")
    plt.show()
