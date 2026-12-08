#imports
import pandas as pd
import numpy as np

# set file path
filePath = "social_media_viral_content_dataset.csv"


#----------------------------   ADDING AND VIEWING THE DATASET   ----------------------------#
# load dataset
rawData = pd.read_csv(filePath)

# make a working copy
workingData = rawData.copy()

# show dataset size
print("Dataset shape")
print(workingData.shape)

# show column names
print("\nColumn names")
print(workingData.columns.tolist())

# show first rows
print("\nFirst five rows")
print(workingData.head())

# show data types
print("\nData types")
print(workingData.dtypes)

# show missing values
print("\nMissing values")
print(workingData.isna().sum())

# show basic numerical summary
print("\nNumerical summary")
print(workingData.describe())



#-----------------------------   CHECKING FOR DATA QUALITY ISSUES   ----------------------------#
# an issue was that there was two different date formats
# show platform label counts
print("Platform labels")
print(workingData["platform"].value_counts(dropna=False))

# show content type label counts
print("\nContent type labels")
print(workingData["content_type"].value_counts(dropna=False))

# show viral label counts
print("\nViral labels")
print(workingData["is_viral"].value_counts(dropna=False))

# count invalid sentiment scores below minus one
invalidLowSentimentCount = (workingData["sentiment_score"] < -1).sum()

# count invalid sentiment scores above one
invalidHighSentimentCount = (workingData["sentiment_score"] > 1).sum()

# show invalid sentiment counts
print("\nInvalid sentiment counts")
print("Below -1:", invalidLowSentimentCount)
print("Above 1:", invalidHighSentimentCount)

# count likes greater than views
likesGreaterThanViewsCount = (workingData["likes"] > workingData["views"]).sum()

# count comments greater than views
commentsGreaterThanViewsCount = (workingData["comments"] > workingData["views"]).sum()

# count shares greater than views
sharesGreaterThanViewsCount = (workingData["shares"] > workingData["views"]).sum()

# show impossible engagement counts
print("\nImpossible engagement metric counts")
print("Likes greater than views:", likesGreaterThanViewsCount)
print("Comments greater than views:", commentsGreaterThanViewsCount)
print("Shares greater than views:", sharesGreaterThanViewsCount)

# convert dates to datetime and force invalid dates to missing
convertedPostDatetime = pd.to_datetime(workingData["post_datetime"], errors="coerce", dayfirst=True)

# count invalid dates
invalidDateCount = convertedPostDatetime.isna().sum()

# show invalid date count
print("\nInvalid date count")
print(invalidDateCount)


#------------------------------   CLEANING THE DATA   ----------------------------#
# make a clean copy of the data
cleanData = workingData.copy()

# standardise platform labels
platformMap = {
    "IG": "Instagram",
    "Insta": "Instagram",
    "instagram": "Instagram",
    "Instagram": "Instagram",
    "Twitter": "X",
    "X.com": "X",
    "X": "X",
    "YT Shorts": "YouTube Shorts",
    "youtube_shorts": "YouTube Shorts",
    "YouTube Shorts": "YouTube Shorts",
    "TikTok": "TikTok"
}

# apply platform label corrections
cleanData["platform"] = cleanData["platform"].replace(platformMap)

# replace missing language values
cleanData["language"] = cleanData["language"].fillna("Unknown")

# replace missing hashtags values
cleanData["hashtags"] = cleanData["hashtags"].fillna("")

# convert post datetime using mixed format parsing
cleanData["post_datetime_clean"] = pd.to_datetime(cleanData["post_datetime"], errors="coerce", format="mixed", dayfirst=True)

# count invalid dates after mixed parsing
invalidDateCountClean = cleanData["post_datetime_clean"].isna().sum()

# set sentiment scores outside valid range to missing
cleanData.loc[cleanData["sentiment_score"] < -1, "sentiment_score"] = np.nan
cleanData.loc[cleanData["sentiment_score"] > 1, "sentiment_score"] = np.nan

# create absolute sentiment score
cleanData["absoluteSentimentScore"] = cleanData["sentiment_score"].abs()

# identify rows with impossible engagement values
cleanData["invalidEngagementMetrics"] = (
    (cleanData["likes"] > cleanData["views"]) |
    (cleanData["comments"] > cleanData["views"]) |
    (cleanData["shares"] > cleanData["views"]) |
    (cleanData["views"] <= 0)
)

# create data for engagement analysis only using valid engagement rows
engagementData = cleanData[cleanData["invalidEngagementMetrics"] == False].copy()

# recompute engagement rate using the engagement metrics
engagementData["engagementRateClean"] = (
    engagementData["likes"] +
    engagementData["comments"] +
    engagementData["shares"]
) / engagementData["views"]

# create engagement rate group for hypothesis one
engagementData["engagementAboveEightPercent"] = engagementData["engagementRateClean"] > 0.08

# create sentiment data using valid sentiment rows
sentimentData = engagementData.dropna(subset=["sentiment_score", "absoluteSentimentScore"]).copy()

# print cleaned platform labels
print("Cleaned platform labels")
print(cleanData["platform"].value_counts(dropna=False))

# print missing values after cleaning
print("\nMissing values after cleaning")
print(cleanData.isna().sum())

# print invalid date count after cleaning
print("\nInvalid date count after mixed parsing")
print(invalidDateCountClean)

# print engagement rows removed
# this is how many rows are removed
print("\nInvalid engagement rows")
print(cleanData["invalidEngagementMetrics"].sum())

# print engagement analysis shape
# this is how many rows are left
print("\nEngagement analysis dataset shape")
print(engagementData.shape)

# print sentiment analysis shape
print("\nSentiment analysis dataset shape")
print(sentimentData.shape)

# show recomputed engagement rate summary
print("\nClean engagement rate summary")
print(engagementData["engagementRateClean"].describe())

# compare old and new engagement rates
engagementData["engagementRateDifference"] = (
    engagementData["engagement_rate"] - engagementData["engagementRateClean"]
).abs()

# show engagement rate difference summary
print("\nEngagement rate difference summary")
print(engagementData["engagementRateDifference"].describe())


#------------------------------   SUMMARISING THE CLEANING   ----------------------------#
# count original rows
originalRowCount = len(rawData)

# count cleaned engagement rows
engagementRowCount = len(engagementData)

# count sentiment rows
sentimentRowCount = len(sentimentData)

# count removed engagement rows
removedEngagementRowCount = originalRowCount - engagementRowCount

# create cleaning summary table
cleaningSummary = pd.DataFrame({
    "cleaningIssue": [
        "Original rows",
        "Rows with invalid engagement metrics removed from engagement analysis",
        "Rows available for engagement analysis",
        "Rows available for sentiment analysis",
        "Missing language values replaced with Unknown",
        "Missing hashtags values replaced with blank text",
        "Invalid dates converted to missing",
        "Invalid sentiment scores converted to missing"
    ],
    "count": [
        originalRowCount,
        removedEngagementRowCount,
        engagementRowCount,
        sentimentRowCount,
        rawData["language"].isna().sum(),
        rawData["hashtags"].isna().sum(),
        cleanData["post_datetime_clean"].isna().sum(),
        cleanData["sentiment_score"].isna().sum() - rawData["sentiment_score"].isna().sum()
    ]
})

# print cleaning summary table
print("Cleaning summary")
print(cleaningSummary)

# create platform summary table
platformSummary = engagementData.groupby("platform").agg(
    postCount=("post_id", "count"),
    medianEngagementRate=("engagementRateClean", "median"),
    meanEngagementRate=("engagementRateClean", "mean"),
    viralRate=("is_viral", "mean")
).reset_index()

# sort platform summary by median engagement rate
platformSummary = platformSummary.sort_values("medianEngagementRate", ascending=False)

# print platform summary table
print("\nPlatform summary")
print(platformSummary)

# create viral summary table
viralSummary = sentimentData.groupby("is_viral").agg(
    postCount=("post_id", "count"),
    medianEngagementRate=("engagementRateClean", "median"),
    meanEngagementRate=("engagementRateClean", "mean"),
    medianAbsoluteSentiment=("absoluteSentimentScore", "median"),
    meanAbsoluteSentiment=("absoluteSentimentScore", "mean")
).reset_index()

# replace viral labels for readability
viralSummary["is_viral"] = viralSummary["is_viral"].replace({
    0: "Non viral",
    1: "Viral"
})

# print viral summary table
print("\nViral summary")
print(viralSummary)

# create engagement group summary for hypothesis one
engagementGroupSummary = engagementData.groupby("engagementAboveEightPercent").agg(
    postCount=("post_id", "count"),
    viralCount=("is_viral", "sum"),
    viralRate=("is_viral", "mean"),
    medianEngagementRate=("engagementRateClean", "median")
).reset_index()

# replace group labels for readability
engagementGroupSummary["engagementAboveEightPercent"] = engagementGroupSummary["engagementAboveEightPercent"].replace({
    False: "8 percent or lower",
    True: "Greater than 8 percent"
})

# print engagement group summary
print("\nEngagement group summary")
print(engagementGroupSummary)

# create content type summary table
contentTypeSummary = engagementData.groupby("content_type").agg(
    postCount=("post_id", "count"),
    medianEngagementRate=("engagementRateClean", "median"),
    viralRate=("is_viral", "mean")
).reset_index()

# sort content type summary by post count
contentTypeSummary = contentTypeSummary.sort_values("postCount", ascending=False)

# print content type summary table
print("\nContent type summary")
print(contentTypeSummary)

# save cleaned datasets for evidence
cleanData.to_csv("cleanedSocialMediaDataAllRows.csv", index=False)

# save engagement dataset for evidence
engagementData.to_csv("cleanedSocialMediaEngagementData.csv", index=False)

# save sentiment dataset for evidence
sentimentData.to_csv("cleanedSocialMediaSentimentData.csv", index=False)

# save summary tables for report
cleaningSummary.to_csv("cleaningSummary.csv", index=False)

# save platform summary for report
platformSummary.to_csv("platformSummary.csv", index=False)

# save viral summary for report
viralSummary.to_csv("viralSummary.csv", index=False)

# save engagement group summary for report
engagementGroupSummary.to_csv("engagementGroupSummary.csv", index=False)

# save content type summary for report
contentTypeSummary.to_csv("contentTypeSummary.csv", index=False)

# confirm files saved
print("\nSummary files saved")



#------------------------------   VISUALISING THE CLEANING   ----------------------------#
# import plotting library
import matplotlib.pyplot as plt

# create readable viral label column
sentimentData["viralLabel"] = sentimentData["is_viral"].replace({
    0: "Non viral",
    1: "Viral"
})

# create readable viral label column in engagement data
engagementData["viralLabel"] = engagementData["is_viral"].replace({
    0: "Non viral",
    1: "Viral"
})

# create histogram for clean engagement rate
plt.figure(figsize=(8, 5))

# plot histogram
plt.hist(engagementData["engagementRateClean"], bins=30)

# add title
plt.title("Distribution of recomputed engagement rate")

# add x axis label
plt.xlabel("Recomputed engagement rate")

# add y axis label
plt.ylabel("Number of posts")

# improve layout
plt.tight_layout()

# save figure
plt.savefig("figure1EngagementRateHistogram.png", dpi=300)

# show figure
plt.show()

# create boxplot data grouped by platform
platformBoxplotData = [
    engagementData[engagementData["platform"] == platform]["engagementRateClean"]
    for platform in sorted(engagementData["platform"].unique())
]

# create platform labels
platformLabels = sorted(engagementData["platform"].unique())

# create boxplot for engagement rate by platform
plt.figure(figsize=(8, 5))

# plot boxplot
plt.boxplot(platformBoxplotData, labels=platformLabels)

# add title
plt.title("Recomputed engagement rate by platform")

# add x axis label
plt.xlabel("Platform")

# add y axis label
plt.ylabel("Recomputed engagement rate")

# rotate x labels
plt.xticks(rotation=20)

# improve layout
plt.tight_layout()

# save figure
plt.savefig("figure2EngagementRateByPlatformBoxplot.png", dpi=300)

# show figure
plt.show()

# create boxplot data grouped by viral label
sentimentBoxplotData = [
    sentimentData[sentimentData["viralLabel"] == "Non viral"]["absoluteSentimentScore"],
    sentimentData[sentimentData["viralLabel"] == "Viral"]["absoluteSentimentScore"]
]

# create boxplot for absolute sentiment by viral label
plt.figure(figsize=(8, 5))

# plot boxplot
plt.boxplot(sentimentBoxplotData, labels=["Non viral", "Viral"])

# add title
plt.title("Absolute sentiment score by viral status")

# add x axis label
plt.xlabel("Viral status")

# add y axis label
plt.ylabel("Absolute sentiment score")

# improve layout
plt.tight_layout()

# save figure
plt.savefig("figure3AbsoluteSentimentByViralStatusBoxplot.png", dpi=300)

# show figure
plt.show()

# confirm figures saved
print("Figures saved")
print("figure1EngagementRateHistogram.png")
print("figure2EngagementRateByPlatformBoxplot.png")
print("figure3AbsoluteSentimentByViralStatusBoxplot.png")



#------------------------------   HYPOTHESIS TESTING   ----------------------------#
# import statistical tests
from scipy.stats import chi2_contingency
from scipy.stats import kruskal
from scipy.stats import mannwhitneyu

# set significance level
alphaValue = 0.05

# create contingency table for hypothesis one
hypothesisOneTable = pd.crosstab(
    engagementData["engagementAboveEightPercent"],
    engagementData["is_viral"]
)

# run chi square test for hypothesis one
chiSquareStatistic, chiSquarePValue, chiSquareDegreesFreedom, chiSquareExpected = chi2_contingency(hypothesisOneTable)

# print hypothesis one results
print("\nHypothesis 1 chi square test")
print("Contingency table")
print(hypothesisOneTable)
print("Chi square statistic:", chiSquareStatistic)
print("P value:", chiSquarePValue)
print("Degrees of freedom:", chiSquareDegreesFreedom)
print("Significance level:", alphaValue)

# interpret hypothesis one
if chiSquarePValue < alphaValue:
    print("Result: reject the null hypothesis")
else:
    print("Result: fail to reject the null hypothesis")

# create platform groups for hypothesis two
instagramEngagement = engagementData[engagementData["platform"] == "Instagram"]["engagementRateClean"]
tiktokEngagement = engagementData[engagementData["platform"] == "TikTok"]["engagementRateClean"]
xEngagement = engagementData[engagementData["platform"] == "X"]["engagementRateClean"]
youtubeShortsEngagement = engagementData[engagementData["platform"] == "YouTube Shorts"]["engagementRateClean"]

# run kruskal wallis test for hypothesis two
kruskalStatistic, kruskalPValue = kruskal(
    instagramEngagement,
    tiktokEngagement,
    xEngagement,
    youtubeShortsEngagement
)

# print hypothesis two results
print("\nHypothesis 2 Kruskal Wallis test")
print("Kruskal Wallis statistic:", kruskalStatistic)
print("P value:", kruskalPValue)
print("Significance level:", alphaValue)

# interpret hypothesis two
if kruskalPValue < alphaValue:
    print("Result: reject the null hypothesis")
else:
    print("Result: fail to reject the null hypothesis")

# create sentiment groups for hypothesis three
nonViralAbsoluteSentiment = sentimentData[sentimentData["is_viral"] == 0]["absoluteSentimentScore"]
viralAbsoluteSentiment = sentimentData[sentimentData["is_viral"] == 1]["absoluteSentimentScore"]

# run mann whitney u test for hypothesis three
mannWhitneyStatistic, mannWhitneyPValue = mannwhitneyu(
    viralAbsoluteSentiment,
    nonViralAbsoluteSentiment,
    alternative="greater"
)

# print hypothesis three results
print("\nHypothesis 3 Mann Whitney U test")
print("Mann Whitney U statistic:", mannWhitneyStatistic)
print("P value:", mannWhitneyPValue)
print("Significance level:", alphaValue)

# interpret hypothesis three
if mannWhitneyPValue < alphaValue:
    print("Result: reject the null hypothesis")
else:
    print("Result: fail to reject the null hypothesis")

# save hypothesis results to table
hypothesisResults = pd.DataFrame({
    "hypothesis": [
        "Posts above 8 percent engagement are more likely to be viral",
        "Median engagement rate differs between platforms",
        "Viral posts have higher absolute sentiment than non viral posts"
    ],
    "testUsed": [
        "Chi square test of independence",
        "Kruskal Wallis test",
        "Mann Whitney U test"
    ],
    "testStatistic": [
        chiSquareStatistic,
        kruskalStatistic,
        mannWhitneyStatistic
    ],
    "pValue": [
        chiSquarePValue,
        kruskalPValue,
        mannWhitneyPValue
    ],
    "alpha": [
        alphaValue,
        alphaValue,
        alphaValue
    ]
})

# save hypothesis results
hypothesisResults.to_csv("hypothesisResults.csv", index=False)

# print saved hypothesis results
print("\nHypothesis results table")
print(hypothesisResults)

# confirm hypothesis file saved
print("\nHypothesis results saved")




#------------------------------   INTERPRETING THE HYPOTHESIS TESTING   ----------------------------#
# calculate viral rates for engagement groups
lowEngagementViralRate = 825 / 882
highEngagementViralRate = 485 / 1003

# print viral rates as percentages
print("\nHypothesis 1 viral rate percentages")
print("8 percent or lower viral rate:", round(lowEngagementViralRate * 100, 2), "%")
print("Greater than 8 percent viral rate:", round(highEngagementViralRate * 100, 2), "%")

# calculate platform median percentages
platformSummary["medianEngagementRatePercent"] = platformSummary["medianEngagementRate"] * 100

# print platform median percentages
print("\nPlatform median engagement rate percentages")
print(platformSummary[["platform", "medianEngagementRatePercent"]])

# calculate sentiment median comparison
nonViralMedianSentiment = nonViralAbsoluteSentiment.median()
viralMedianSentiment = viralAbsoluteSentiment.median()

# print sentiment medians
print("\nAbsolute sentiment medians")
print("Non viral median absolute sentiment:", nonViralMedianSentiment)
print("Viral median absolute sentiment:", viralMedianSentiment)