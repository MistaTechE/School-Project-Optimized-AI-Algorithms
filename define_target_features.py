#define_target_features.py
from sklearn.model_selection import train_test_split
def define_model(dataframe):

    #define target
    target = "healthRiskScore"
    y = dataframe[target]

    all_features = [
        "datetimeEpoch", "tempmax", "tempmin", "temp",
        "feelslikemax", "feelslikemin", "feelslike",
        "pm2.5", "no2", "co2", "dew", "humidity",
        "precip", "precipprob", "precipcover",
        "windgust", "windspeed", "winddir",
        "pressure", "cloudcover", "visibility",
        "solarradiation", "solarenergy", "uvindex",
        "severerisk", "sunriseEpoch", "sunsetEpoch",
        "moonphase", "tempRange", "heatIndex", "severityScore",
        "month", "dayOfWeek", "isWeekend"
    ]

    #keep only columns that exist after correlated feature removal
    features = [col for col in all_features if col in dataframe.columns]
    #TODO try printing
    #print("*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#**#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#**#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*#*")
    #print(features)

    X = dataframe[features]

    #split into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, y_train, X_test, y_test, features



