
# Imports
import email
import re
from collections import defaultdict
import math
import os

def load_tokens(email_path):
    tokens = []
    testEmail = open(email_path, "r", errors="ignore")
    message = email.message_from_file(testEmail)

    for line in email.iterators.body_line_iterator(message):

        line_tokens = re.findall(r'\S+', line)
        tokens.extend(line_tokens)

    return tokens

def log_probs(email_paths, smoothing):
    wordDict = defaultdict(int)

    wordsTotal = 0

    # Gets tokens for each path and counts them
    for path in email_paths:
        tokens = load_tokens(path)
        for token in tokens:
            wordDict[token] += 1
            wordsTotal += 1

    vocabulary = set(wordDict.keys())
    logProbs = {}

    uniqueWordsTotal = len(vocabulary)

    # Calculates log probs for each word with smoothing
    for word in vocabulary:
        count = wordDict[word] + smoothing

        logProb = math.log(count / (wordsTotal + smoothing * (uniqueWordsTotal + 1)))
        logProbs[word] = (logProb)

    # Calculates log prob for UNK
    unkProb = math.log(smoothing / (wordsTotal + smoothing * (uniqueWordsTotal + 1)))
    logProbs['<UNK>'] = (unkProb)

    return logProbs


class SpamFilter(object):

    def __init__(self, spam_dir, ham_dir, smoothing):
        # Spam and Ham
        self.spam_log_probs = self.compute_log_probs(spam_dir, smoothing)
        self.ham_log_probs = self.compute_log_probs(ham_dir, smoothing)

        # P(spam) and P(¬spam)
        self.num_spam_emails = len(os.listdir(spam_dir))
        self.num_ham_emails = len(os.listdir(ham_dir))

        total_emails = self.num_spam_emails + self.num_ham_emails

        self.p_spam = self.num_spam_emails / total_emails
        self.p_not_spam = self.num_ham_emails / total_emails

    def compute_log_probs(self, email_dir, smoothing):
        emailPaths = [os.path.join(email_dir, filename) for filename in os.listdir(email_dir)]

        return log_probs(emailPaths, smoothing)
    
    def is_spam(self, email_path):
        tokens = load_tokens(email_path)

        logSpam = 0
        logHam = 0

        # Checks for tokens not encountered
        for token in tokens:
            if token in self.spam_log_probs:
                logSpam += self.spam_log_probs[token]
            else:
                logSpam += self.spam_log_probs['<UNK>']

            if token in self.ham_log_probs:
                logHam += self.ham_log_probs[token]
            else:
                logHam += self.ham_log_probs['<UNK>']

        logOddsRatio = logSpam - logHam

        # Compares the ratio with 0
        return logOddsRatio > 0


    def most_indicative_spam(self, n):
        indicativeValues = {}

        # loops through getting indicative values for each word
        for word in self.spam_log_probs:
            if word != '<UNK>':
                logSpamProb = self.spam_log_probs[word]
                logHamProb = self.ham_log_probs.get(word, self.ham_log_probs['<UNK>'])
                indicativeValues[word] = math.log(logSpamProb / logHamProb)

        # Sorts by descending
        sorted_words = sorted(indicativeValues.keys(), key = lambda word: indicativeValues[word], reverse = True)

        return sorted_words[:n]

    def most_indicative_ham(self, n):
        # Calculate the indicative values for each word
        indicativeValues = {}

        # loops through getting indicative values for each word
        for word in self.spam_log_probs:
            if word != '<UNK>':
                logSpamProb = self.spam_log_probs[word]
                logHamProb = self.ham_log_probs.get(word, self.ham_log_probs['<UNK>'])
                indicativeValues[word] = math.log(logHamProb / logSpamProb)

        # Sorts by descending
        sorted_words = sorted(indicativeValues.keys(), key = lambda word: indicativeValues[word], reverse = True)

        return sorted_words[:n]


