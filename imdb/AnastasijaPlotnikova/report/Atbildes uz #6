#6
1. Kā teksts kļūst par skaitļiem? 
TfidfVectorizer sadala tekstu vārdos un vārdu pāros un pārvērš tos TF-IDF skaitļu vektoros. Loģistiskā regresija šīm pazīmēm piešķir svarus un pēc tiem nosaka pozitīvu vai negatīvu klasi.

2. Kā parametri ietekmēja rezultātu? 
Bāzes modeļa accuracy bija 88,28%; pievienojot bigrammas un 20 000 pazīmju, tā sasniedza 89,50%. Gala modelis sasniedza 90,60%. Savukārt stop_words="english" rezultātu pazemināja līdz 87,98%, jo tiek izņemti arī sentimentam svarīgi vārdi, piemēram, noliegumi.

3. Kāpēc modelis kļūdījās? 
Tas balstās vārdu svariem, bet labi nesaprot kontekstu un to, uz kuru filmu attiecas vērtējums. Kļūdainajos piemēros ir arī atsauksmes, kuru teksts izklausās pozitīvs, lai gan datu kopa tās marķē kā negatīvas — iespējams, marķējuma troksnis.