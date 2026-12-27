# Stage 1: the classical analysis (chi-square, Cramer's V, nested logistic models, G-tests, AIC, VIF, Cook's distance)
suppressMessages({library(dplyr); library(car); library(pROC)}); options(width=150, scipen=6)
r <- read.csv("diabetic_data.csv", na.strings="?") %>% filter(gender!="Unknown/Invalid", !discharge_disposition_id %in% c(11,13,14,19,20,21)) %>%
  arrange(encounter_id) %>% distinct(patient_nbr, .keep_all=TRUE)
dg <- function(x){n<-suppressWarnings(as.numeric(as.character(x)));f<-floor(n);o<-rep("Other",length(n));k<-!is.na(n)
 o[k&((n>=390&n<460)|f==785)]<-"Circulatory";o[k&((n>=460&n<520)|f==786)]<-"Respiratory";o[k&((n>=520&n<580)|f==787)]<-"Digestive";o[k&f==250]<-"Diabetes"
 o[k&n>=800&n<1000]<-"Injury";o[k&n>=710&n<740]<-"Musculoskeletal";o[k&((n>=580&n<630)|f==788)]<-"Genitourinary";o[k&n>=140&n<240]<-"Neoplasms";factor(o,levels=unique(c("Circulatory",sort(unique(o)))))}
c0 <- r$discharge_disposition_id
d <- r %>% transmute(y=as.integer(readmitted=="<30"), age=factor(age), gender, race=ifelse(is.na(race),"Unknown",race),
  inp=factor(ifelse(number_inpatient>=4,"4+",number_inpatient)), emer=factor(ifelse(number_emergency>=2,"2+",number_emergency)), out=factor(ifelse(number_outpatient>=1,"1+","0")),
  dx=dg(diag_1), a1c=A1Cresult, glu=max_glu_serum, ins=factor(insulin,levels=c("No","Down","Steady","Up")), chg=change, dm=diabetesMed,
  stay=cut(time_in_hospital,c(0,2,4,7,14)), nlab=num_lab_procedures, nproc=num_procedures, nmed=num_medications, ndx=number_diagnoses,
  pooled=factor(case_when(c0==1~"Home",c0%in%c(6,8)~"Home health",c0==7~"AMA",c0%in%c(18,25,26)~"Unknown",TRUE~"Facility"),levels=c("Home","Home health","Facility","AMA","Unknown")),
  split=factor(case_when(c0%in%c(1,16,17)~"Home",c0%in%c(6,8)~"Home health",c0==7~"AMA",c0%in%c(18,25,26)~"Unknown",c0%in%c(3,4,24)~"Nursing",c0==22~"Rehab",TRUE~"Hospital"),levels=c("Home","Home health","Nursing","Rehab","Hospital","AMA","Unknown")))
d$fac <- as.integer(d$split %in% c("Nursing","Rehab","Hospital"))
d$fdx <- factor(ifelse(d$fac==1 & d$dx!="Circulatory", as.character(d$dx), "None")); d$fdx <- relevel(d$fdx,"None")
cat("n",nrow(d),"rate",mean(d$y),"\n")
ch <- function(v){t<-table(d[[v]],d$y);k<-suppressWarnings(chisq.test(t,correct=FALSE));data.frame(var=v,chi=unname(k$statistic),df=unname(k$parameter),p=k$p.value,V=sqrt(unname(k$statistic)/sum(t)))}
ct <- bind_rows(lapply(c("split","inp","stay","age","dx","emer","dm","ins","out","race","chg","a1c","glu","gender"),ch)); print(ct %>% mutate(across(c(chi,V),~round(.x,3)),p=signif(p,3))); write.csv(ct,"s1_chisq.csv",row.names=FALSE)
f <- list(M0=y~1, M1=y~age+gender+race, M2=~.+inp+emer+out, M3=~.+dx+stay+a1c+glu+ins+chg+dm+nlab+nproc+nmed+ndx, M4=~.+pooled, M5=~.-pooled+split, M6=~.+fdx)
m <- list(); for(i in seq_along(f)) m[[i]] <- if(i<=2) glm(f[[i]],binomial,d) else update(m[[i-1]],f[[i]])
tb <- data.frame(model=names(f),k=sapply(m,function(z)length(coef(z))),dev=sapply(m,deviance),AIC=sapply(m,AIC),AUC=sapply(m,function(z)as.numeric(auc(roc(d$y,fitted(z),quiet=TRUE)))))
tb$dG <- c(NA,-diff(tb$dev)); tb$ddf <- c(NA,diff(tb$k)); tb$p <- pchisq(tb$dG,tb$ddf,lower.tail=FALSE); tb$McF <- 1-tb$dev/tb$dev[1]; print(tb,digits=6); write.csv(tb,"s1_nested.csv",row.names=FALSE)
v<-vif(m[[6]]); print(max(v[,3]^2)); cat("Cook max",max(cooks.distance(m[[7]])),"\n")
or<-function(z,k)round(exp(c(coef(z)[k],confint.default(z)[k,])),2); print(or(m[[5]],"pooledFacility"));print(or(m[[6]],"splitNursing"));print(or(m[[6]],"splitRehab"));print(or(m[[5]],"inp4+"));print(or(m[[6]],"inp4+"))
p<-fitted(m[[7]]); cat("acc at .5",mean((p>=.5)==d$y),"always no",mean(d$y==0),"flagged",sum(p>=.5),"\n")
