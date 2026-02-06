#------------------------------------------------------------------
data=read.csv("C:\\Users\\Hema Kalai\\Downloads\\DATA\\loan_dataset.csv")
data=data[,-c(1,4)]
View(data)

#--------EDA------------
dim(data)
str(data)
head(data)
summary(data)
#---------------------Histogram---------------------
# Combine all plots in one window
# Let's make a 3x3 grid (adjust rows/cols as needed)
par(mfrow = c(3, 3), mar = c(4, 4, 2, 1)) # mfrow = rows, cols; mar = margins

# Numeric features
numeric_features <- c("ApplicantIncome", "CoapplicantIncome", "LoanAmount")
for (feature in numeric_features) {
  hist(data[[feature]],
       main = paste("Histogram of", feature),
       xlab = feature,
       col = "purple",
       border = "black")
}

# Categorical features
categorical_features <- c("Gender", "Married", "Education", "Self_Employed", "Property_Area", "Loan_Status")
for (feature in categorical_features) {
  counts <- table(data[[feature]])
  barplot(counts,
          main = paste("Bar plot of", feature),
          col = "green",
          border = "black")
}

# Reset layout
par(mfrow = c(1,1))

#converting data types
data$Gender = factor(data$Gender,
                     levels = c('Female', 'Male'),
                     labels = c(1, 2))
data$Married = factor(data$Married,
                     levels = c('Yes', 'No'),
                     labels = c(1, 2))
data$Education = factor(data$Education,
                            levels = c('Graduate', 'Not Graduate'),
                            labels = c(1, 2))
data$Self_Employed = factor(data$Self_Employed,
                      levels = c('Yes', 'No'),
                      labels = c(1, 2))
data$Property_Area = factor(data$Property_Area,
                            levels = c('Rural', 'Semiurban','Urban'),
                            labels = c(1, 2,3))
data$Loan_Status<-factor(data$Loan_Status,levels=c("N","Y"))

#Data cleaning
colSums(is.na(data))
library(DescTools)

data$Gender[is.na(data$Gender)]<-Mode(na.omit(data$Gender))
data$Married[is.na(data$Married)]<-Mode(na.omit(data$Married))
data$Self_Employed[is.na(data$Self_Employed)]<-Mode(na.omit(data$Self_Employed))

data$LoanAmount[is.na(data$LoanAmount)]<-median(na.omit(data$LoanAmount))
data$Loan_Amount_Term[is.na(data$Loan_Amount_Term)]<-median(na.omit(data$Loan_Amount_Term))
data$Credit_History[is.na(data$Credit_History)]<-median(na.omit(data$Credit_History))

#Data transformation
data$Gender<-as.numeric(data$Gender)
data$Married<-as.numeric(data$Married)
data$Education<-as.numeric(data$Education)
data$Property_Area<-as.numeric(data$Property_Area)
data$Self_Employed<-as.numeric(data$Self_Employed)

#--------Spliting--------
library(caTools)
set.seed(123)
split = sample.split(data$Loan_Status, SplitRatio = 0.75)
training_set = subset(data, split == TRUE)
test_set = subset(data, split == FALSE)

# Feature Scaling  
training_set[-11] = scale(training_set[-11])

#except for the target column
test_set[-11] = scale(test_set[-11])

#------------------------Random Forest-------------------------
data$Loan_Status = factor(data$Loan_Status,
                          levels = c('N', 'Y'),
                          labels = c(0,1))
data$Loan_Status<-factor(data$Loan_Status,levels=c(0,1))

# Splitting the dataset into the Training set and Test set
# install.packages('caTools')
library(caTools)
set.seed(123)
split = sample.split(data$Loan_Status, SplitRatio = 0.75)
training_set = subset(data, split == TRUE)
test_set = subset(data, split == FALSE)

# Feature Scaling  
training_set[-11] = scale(training_set[-11])

#except for the target column
test_set[-11] = scale(test_set[-11])

# Fitting Random Forest Classification to the Training set
# install.packages('randomForest')
library(randomForest)
classifier = randomForest(Loan_Status ~ ., data = data, ntree = 500)

# Predict on test set
y_pred = predict(classifier, newdata = test_set[-11])

# Evaluate
cm = table(test_set[, 11], y_pred)
print(cm)

Accuracy=sum(diag(cm)/sum(cm))
Accuracy#0.3116883

library(caret)
set.seed(123)
train.control <- trainControl(method = "repeatedcv", 
                              number = 20, repeats = 15)
#Train the model
model <- train(Loan_Status ~., data = data, method = "rf",
               trControl = train.control)
#Summarize the results
print(model)
# Accuracy   Kappa    
# 0.8086078  0.4767618

#----------------------LOGISTIC REGRESSION--------------------
classifier = glm(formula = Loan_Status ~ .,#output
                 family = binomial,
                 data = training_set)
summary(classifier)

# Predicting the Test set results
prob_pred = predict(classifier, type = 'response',newdata = test_set)
prob_pred

y_pred = ifelse(prob_pred > 0.5, 1, 0)
y_pred

#Confusion Matrix
cm = table(test_set[, 11], y_pred)
cm

Accuracy=sum(diag(cm)/sum(cm))
Accuracy #0.8376623

#Repeated K-fold cross-validation
library(caret)
set.seed(123)
train.control <- trainControl(method = "repeatedcv", 
                              number = 20, repeats = 15)
#Train the model
model <- train(Loan_Status ~., data = data, method = "glm",
               trControl = train.control)

#Summarize the results
print(model)

# Accuracy   Kappa   
# 0.8090455  0.474908

#---------------------SVM----------------------------
library(e1071)        
# Train SVM classifier
svm_classifier <- svm(formula = Loan_Status ~ .,
                      data = training_set,
                      type = 'C-classification',
                      kernel = 'linear')

# Predict using SVM
y_pred <- predict(svm_classifier, newdata = test_set)

# Compute Accuracy
cm <- table(test_set$Loan_Status, y_pred)
cm
accuracy <- sum(diag(cm)) / sum(cm)
accuracy # 0.8376623

#Repeated K-fold cross-validation
library(caret)
library(kernlab)
library(e1071)  

set.seed(123)
train.control <- trainControl(method = "repeatedcv", 
                              number = 10, repeats = 3)
#Train the model
model <- train(Loan_Status ~., data = data, method = "svmLinear",
               trControl = train.control)
#Summarize the results
print(model)

#Accuracy  Kappa    
#0.809603  0.4776804

#-------------------PCA-----------------

library(caTools)
library(caret)
library(e1071)
library(Rfast)
library(factoextra)

pca_components <- 2
pca_model <- preProcess(x = training_set[-11], method = 'pca', pcaComp = pca_components)
training_set_pca <- predict(pca_model, training_set)
test_set_pca <- predict(pca_model, test_set)

#------------------VISUALIZATION----------------------------

# Visualization using plotly
library(plotly)
# Create a scatter plot of the PCA components
pca_plot <- plot_ly(data = training_set_pca, x = ~PC1, y = ~PC2, color = ~Loan_Status,
                    type = "scatter", mode = "markers",
                    marker = list(size = 5))

# Customize the plot layout
pca_plot <- pca_plot %>% layout(
  title = "PCA Components Scatter Plot",
  xaxis = list(title = "PC1"),
  yaxis = list(title = "PC2")
)
# Show the plot
pca_plot

#---------------------------------------------------------------------------------

#                         Cross validation
#Accuracy               Before       After 
#Logistic Regression :  0.8376623    0.8090455
#SVM                 :  0.8376623    0.809603
#Random Forest       :  0.3116883    0.8086078 


