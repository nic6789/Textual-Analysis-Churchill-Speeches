###### R script ######

### Libraries
library(readr) 
library(gridExtra) 
library(tidyverse) 
library(tidytext) 
library(tm) 
library(textstem)
library(stopwords)
library(wordcloud) 
library(wordcloud2) 
library(ggwordcloud) 
library(topicmodels) 
library(ldatuning) 
library(lda)

######### 1) Data cleaning ####

###### 1.1) Function to perform data cleaning
clean.corpus <- function(corpus){
  corpus <- tm_map(corpus, content_transformer(tolower))
  corpus <- tm_map(corpus, content_transformer(str_replace_all), 
                   "-", " ")
  corpus <- tm_map(corpus, removePunctuation)
  corpus <- tm_map(corpus, removeNumbers)
  corpus <- tm_map(corpus, stripWhitespace)
  return(corpus)
}

###### 1.2) Import the data
data <- VCorpus(DirSource("Data"))
data_cleaned <- clean.corpus(corpus = data)
stat <- inspect(data_cleaned)

###### 1.3) Converting the data into a data frame
tidy_data <- tidy(x = data_cleaned)
data_df <- data.frame(date = tidy_data$id, text = tidy_data$text)

for(i in 1:32) {
  data_df$date[i] <- gsub(".txt", "", data_df$date[i])
}

###### 1.4) Setting dates
data_df$date <- as.Date(data_df$date)
data_df$year <- year(data_df$date)

###### 1.5) From data frame to tibble 
data_tibble <- as_tibble(data_df)

###### 1.6) Tokenization and stopwords deletion
data_token <- data_tibble %>% 
  unnest_tokens(word, text) %>% 
  filter(str_length(word) > 1) %>% 
  filter(!str_detect(word, "[0-9]")) %>% 
  anti_join(stop_words, by = "word") 


###### 1.6) Lemmatization
data_lemma <- data_token %>%
  mutate(lemma = lemmatize_words(word)) %>%
  mutate(lemma = sapply(lemma, function(x) x[1])) %>% 
  mutate(lemma = as.character(lemma, unlist)) %>% 
  filter(str_length(word) > 1)

###### 1.7) word count (absolute and per year)
word_count <- data_lemma %>%
  count(lemma)

word_count_year <- data_lemma %>% 
  count(lemma, year)

###### 1.8) Document term matrix with tf_idf weights
dtm <- data_lemma %>% 
  count(date, lemma) %>% 
  bind_tf_idf(lemma, date, n) %>% 
  select(date, lemma, tf) %>% 
  spread(lemma, tf, fill = 0) %>% 
  tm::as.DocumentTermMatrix(weighting = weightTfIdf)

inspect(dtm)
removeSparseTerms(dtm, 0.6)
inspect(dtm)

######### 2) Data Visualization ####

###### 2.1)  Words frequency
keywords <- subset(x = word_count, subset = n>120,
                   select = c(lemma, n))

windows()
ggplot(data = keywords, aes(lemma, n, fill = lemma)) + 
  geom_col() +
  geom_smooth() +
  theme(axis.title.x=element_blank(),
        axis.text.x=element_blank(),
        axis.ticks.x=element_blank()) +  
  xlab("lemmas") +
  ylab("frequency")

###### 2.2) Word Cloud
windows()
par(mar = c(0, 2, 0, 2)) 
wordcloud(word_count$lemma, 
          word_count$n, max.words = 120, 
          rot.per = 0.5, colors = brewer.pal(6, "Dark2"))

### 2.2.1) word cloud per year

windows()
par(mar = c(0, 2.6, 0, 2.6), mfrow = c(2,2))

wordcloud(word_count_year$lemma[which(word_count_year$year == c(1938,1939))],
          word_count_year$n,
          max.words = 500, 
          rot.per = 0.25, colors = brewer.pal(8, "Dark2"))
text(x = 0.25, y = 1, cex = 1, paste("years: 1938 - 1939"))


wordcloud(word_count_year$lemma[which(word_count_year$year == c(1938,1939))],
          word_count_year$n,
          max.words = 500, 
          rot.per = 0.25, colors = brewer.pal(8, "Dark2"))
text(x = 0.25, y = 1, cex = 1, paste("years: 1940 - 1941"))

wordcloud(word_count_year$lemma[which(word_count_year$year == c(1942,1943))],
          word_count_year$n,
          max.words = 500, 
          rot.per = 0.25, colors = brewer.pal(8, "Dark2"))
text(x = 0.25, y = 1, cex = 1, paste("years: 1942 - 1943"))

wordcloud(word_count_year$lemma[which(word_count_year$year == c(1944,1945,1946))],
          word_count_year$n,
          max.words = 500, 
          rot.per = 0.25, colors = brewer.pal(8, "Dark2"))
text(x = 0.25, y = 1, cex = 1, paste("years: 1944 - 1946"))

###### 2.3)  Comparison clouds

### 2.3.1) Preparing the data
speech1 <- data_lemma[data_lemma$date == "1940-06-04",] %>%
  group_by(lemma, date) %>% 
  count() 

speech2 <- data_lemma[data_lemma$date == "1944-06-06",] %>%
  group_by(lemma, date) %>% 
  count() 

speeches <- bind_rows(speech1, speech2) %>% 
  spread(date, n, fill = 0) %>% 
  column_to_rownames("lemma") %>% 
  as.matrix()

### 2.3.2) Cloud
windows()
comparison.cloud(speeches, 
                 max.words = 200, 
                 random.order = FALSE, 
                 title.size = 2.0, 
                 colors = brewer.pal(ncol(speeches),"Set1"))

######### 3) n-grams ####

###### 3.1) Bigrams
bigrams <- data_df %>% 
  unnest_tokens(bigram, text, token = "ngrams", n = 2) %>%
  separate(bigram, c("word1", "word2"), sep = " " ) %>%
  mutate(word1 = lemmatize_words(word1)) %>%
  mutate(word2 = lemmatize_words(word2)) %>%
  filter(!word1 %in% stop_words$word) %>%
  filter(!word2 %in% stop_words$word) %>% 
  unite(bigram, word1, word2, sep = " ") %>% 
  filter(bigram != "NA NA")


bigrams_sep <- data_df %>% 
  unnest_tokens(bigram, text, token = "ngrams", n = 2) %>%
  separate(bigram, c("word1", "word2"), sep = " " ) %>%
  mutate(word1 = lemmatize_words(word1)) %>%
  mutate(word2 = lemmatize_words(word2))

bigram_counts <- bigrams %>% 
  count(bigram, sort = TRUE)

bigram_counts15 <- slice(bigram_counts,1:15)

bigram_tfidf <- bigrams %>% 
  count(date,bigram) %>% 
  bind_tf_idf(bigram, date, n) %>%
  arrange(desc(tf_idf))

###### 3.2) Trigrams
trigrams <- data_df %>% 
  unnest_tokens(trigram, text, token = "ngrams", n = 3) %>%
  separate(trigram, c("word1", "word2","word3"), sep = " " ) %>%
  mutate(word1 = lemmatize_words(word1)) %>%
  mutate(word2 = lemmatize_words(word2)) %>%
  mutate(word3 = lemmatize_words(word3)) %>%
  filter(!word1 %in% stop_words$word) %>%
  filter(!word2 %in% stop_words$word) %>%
  filter(!word3 %in% stop_words$word) %>%
  unite(trigram, word1, word2, word3, sep = " ") %>% 
  filter(trigram != "NA NA NA")

trigram_counts <- trigrams %>% 
  count(trigram, sort = TRUE)

trigram_counts15 <- slice(trigram_counts,1:15)

trigram_tfidf <- trigrams %>% 
  count(date,trigram) %>% 
  bind_tf_idf(trigram, date, n) %>%
  arrange(desc(tf_idf))

###### 3.3) n-grams visualization
windows()
ggplot(bigram_counts15, aes(reorder(bigram, +n), n)) +
  geom_bar(stat = "identity", width = 0.62, fill = "deepskyblue1", alpha = 0.85)+
  coord_flip() +
  labs(title = "15 most frequent bigrams",
       x = "Bigram content", y = "Frequency") +
  theme_minimal()

windows()
ggplot(trigram_counts15, aes(reorder(trigram, +n), n)) +
  geom_bar(stat = "identity", width = 0.62, fill = "darkorange1", alpha = 0.85)+
  coord_flip() +
  labs(title = "15 most frequent trigrams",
       x = "Trigram content", y = "Frequency") +
  theme_minimal()

###### 3.4) Word associations

### 3.4.1) air
air_ass <- findAssocs(dtm, "air", 0.5)
air_ass <- as.data.frame(air_ass) 
air_ass$terms <- row.names(air_ass)
air_ass$terms <- factor(air_ass$terms, levels = air_ass$terms)
air_ass$terms <- reorder(air_ass$terms, air_ass$air)

windows()
ggplot(data = air_ass, aes(y = terms, x = air)) + 
  geom_point(size = 2) + 
  theme_minimal() + 
  geom_text(aes(label = air), 
            colour="darkred",vjust = -.5, 
            size=3) + 
  theme(text = element_text(size = 10), 
        axis.title.y = element_blank()) +
  scale_x_reverse()

### 3.4.2) british
brit_ass <- findAssocs(dtm, "british", 0.5)
brit_ass <- as.data.frame(brit_ass)
brit_ass$terms <- row.names(brit_ass)
brit_ass$terms <- factor(brit_ass$terms, levels = brit_ass$terms)
brit_ass$terms <- reorder(brit_ass$terms, brit_ass$british)

windows()
ggplot(data = brit_ass, aes(y = terms, x = british)) +
  geom_point(size = 2) +
  theme_minimal() +
  geom_text(aes(label = british),
            colour="darkred",vjust = -.5,
            size=3) +
  theme(text = element_text(size = 10),
        axis.title.y = element_blank()) +
  scale_x_reverse()


######### 4) Sentiment analysis ####

###### 4.1) Dictionaries
AFINN <- get_sentiments(lexicon = "afinn")
Lexicon1940 <- read_table("1940.csv", col_names = TRUE)


###### 4.2) SA using AFINN dictionary
speech_sent <- data_lemma %>% 
  inner_join(AFINN) %>% 
  group_by(date) %>% 
  summarise(value = sum(value))

###### 4.3) SA using the 1940 specific dictionary
speech_sent2 <- data_lemma %>% 
  inner_join(Lexicon1940) %>% 
  group_by(date) %>% 
  summarise(value = sum(value))


###### 4.4) Descriptive statistics 
stat1 <- c(mean(speech_sent$value), sd(speech_sent$value),
           sd(speech_sent$value)/mean(speech_sent$value))
stat1

stat2 <- c(mean(speech_sent2$value), sd(speech_sent2$value),
           sd(speech_sent2$value)/mean(speech_sent2$value))
stat2

###### 4.4) Sentiment Analysis visualization
sa1 <- ggplot(data = speech_sent, aes(x = date, y = value)) +
  theme_classic() +
  geom_point() +
  geom_smooth(color = "blue", size = 1) +
  geom_hline(yintercept = 0, color = "red", 
             linetype = "solid", size = 1) +
  ylim(-100,100) +
  scale_x_date(date_breaks = "year", date_labels = "%Y") +
  labs(title = "AFINN")

sa2 <- ggplot(data = speech_sent2, aes(x = date, y = value)) +
  theme_classic() +
  geom_point() +
  geom_smooth(color = "purple", size = 1) +
  geom_hline(yintercept = 0, color = "orange", 
             linetype = "solid", size = 1) +
  ylim(-100,100) +
  scale_x_date(date_breaks = "year", date_labels = "%Y") +
  labs(title = "1940 Lexicon")

windows()
grid.arrange(sa1, sa2, ncol = 2)

###### 4.6) Bigrams in sentiment analysis
##          In order to have better understanding we have at a look at
##          the distribution of bigrams with negation words in
##          position 1

negative <- c("never","nobody","nothing","no","not","without")

### 4.6.1) AFINN dictionary
neg_words <- bigrams_sep %>%
  filter(word1 %in% negative) %>%
  inner_join(AFINN, by = c(word2 = "word")) %>%
  count(word2, value, sort = TRUE)

not_words <- neg_words %>%
  mutate(contribution = n * value) %>%
  arrange(desc(abs(contribution))) %>%
  head(15) %>%
  mutate(word2 = reorder(word2, contribution))

### 4.6.2) 1940 dictionary
neg_words2 <- bigrams_sep %>%
  filter(word1 %in% negative) %>%
  inner_join(Lexicon1940, by = c(word2 = "word")) %>%
  count(word2, value, sort = TRUE)

not_words2 <- neg_words2 %>%
  mutate(contribution = n * value) %>%
  arrange(desc(abs(contribution))) %>%
  head(15) %>%
  mutate(word2 = reorder(word2, contribution))

###### 4.7) Negative bigrams visualization

nb1 <- ggplot(data = not_words,
              aes(n * value, word2, fill = n * value > 0)) +
         geom_col(show.legend = FALSE) +
         labs(x = "AFINN value * number of occurrences",
              y = "Words preceded by negation words")

nb2 <- ggplot(data = not_words2,
              aes(n * value, word2, fill = n * value > 0)) +
       geom_col(show.legend = FALSE) +
       labs(x = "1940 lexicon value * number of occurrences",
            y = "Words preceded by negation words")

windows()
grid.arrange(nb1, nb2, ncol = 2)

######### 5) Topic Analysis ####

###### 5.1) DTM with tf weights
sw <- c(stopwords(source = "snowball"), "upon")
data_cleaned1 <- tm_map(data_cleaned, removeWords, sw) 
data_cleaned1 <- tm_map(data_cleaned1, 
                        content_transformer(lemmatize_strings))

dtm_lda <- DocumentTermMatrix(data_cleaned1,
                               control = list(weighting = weightTf))

###### 5.2) Optimal number of topics 
result <- FindTopicsNumber(
  dtm_lda,
  topics = seq(from = 2, to = 30, by = 1),
  metrics = c("Griffiths2004", "CaoJuan2009", 
              "Arun2010", "Deveaud2014"),
  method = "Gibbs",
  control = list(seed = 16),
  mc.cores = 2L,
  verbose = TRUE
)

windows()
FindTopicsNumber_plot(result)

###### 5.3) Fitting the model with k = 5 and k = 11
topics5 <- LDA(dtm_lda, k = 5, control = list(seed = 16))
topics11 <- LDA(dtm_lda, k = 11, control = list(seed = 16))


### 5.3.1) Beta probabilities and most frequent terms
tidy_topics5 <- tidy(topics5, matrix = "beta")
tidy_topics11 <- tidy(topics11, matrix = "beta")

top_terms5 <- tidy_topics5 %>%
  group_by(topic) %>% 
  top_n(15, beta) %>% 
  ungroup() %>%
  arrange(topic, -beta) %>%
  mutate(term = reorder(term, beta))

top_terms11 <- tidy_topics11 %>%
  group_by(topic) %>% 
  top_n(15, beta) %>% 
  ungroup() %>%
  arrange(topic, -beta) %>%
  mutate(term = reorder(term, beta))

windows()
ggplot(data = top_terms5, aes(reorder_within(term, beta, topic), beta, fill = factor(topic))) + 
          geom_col(show.legend = FALSE) +
          facet_wrap(~ topic, scales = "free") +
          coord_flip()  +
          scale_x_reordered() +
          xlab(label = "terms")

windows()
ggplot(data = top_terms11, aes(reorder_within(term, beta, topic), beta, fill = factor(topic))) + 
          geom_col(show.legend = FALSE) +
          facet_wrap(~ topic, scales = "free") +
          coord_flip()  +
          scale_x_reordered() +
  xlab(label = "terms")

####### 5.4) Gamma probabilities
gamma5 <- tidy(topics5, matrix = "gamma") 
gamma11 <- tidy(topics11, matrix = "gamma") 

### 5.4.1) Sorting by documents
gamma5 %>% 
  arrange(document, topic)

gamma11 %>% 
  arrange(document, topic)

### 5.4.2) Distribution over time - Topic visualization
for(k in 1:288) {
  gamma11$document[k] <- gsub(".txt", "", gamma11$document[k])
}

gamma11$document <- as.Date(gamma11$document)

windows()
par(mfrow = c(2,3))
for(g in 1:6) {
  time_gamma <- left_join(data_df, gamma11 %>% filter(topic == g),
                          by = c("date" = "document"))  %>% 
    select(date, gamma, topic)
  plot(x = time_gamma$date, y = time_gamma$gamma, pch = 19,
       col = c("purple"),xlab = "date",
       ylab = "gamma", main = paste("Topic ", g), col.main = "red",
       col.lab = "blue")
  
}
par(mfrow = c(2,3))
for(g in 7:11) {
  time_gamma <- left_join(data_df, gamma11 %>% filter(topic == g),
                          by = c("date" = "document"))  %>% 
    select(date, gamma, topic)
  plot(x = time_gamma$date, y = time_gamma$gamma, pch = 19,
       col = c("purple"),xlab = "date",
       ylab = "gamma", main = paste("Topic ", g), col.main = "red",
       col.lab = "blue")
  
}