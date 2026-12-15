Assistant juridique RAG — Droit du travail marocain
Ce projet est un assistant juridique qui répond aux questions sur le droit du travail marocain à partir d’un corpus de textes officiels. Il recherche des passages pertinents, génère une réponse avec un modèle local et affiche les sources consultées.
Technologies
- Frontend : React
- API : FastAPI
- Recherche : Qdrant
- Génération locale : Ollama avec qwen3:0.6b
- Stockage des documents : MinIO
- Traitement asynchrone : Redis et un worker
- Déploiement : Docker et Kubernetes avec Minikube
- CI/CD : GitHub Actions avec un runner auto-hébergé
Lancer l’application
Démarrer Minikube et vérifier le cluster :
minikube start -p minikube
kubectl config use-context minikube
kubectl get pods -n sysrag
Accéder à l’interface :
kubectl port-forward -n sysrag service/frontend 5173:80
Ouvrir ensuite http://127.0.0.1:5173. Garder le terminal du port-forward ouvert.
CI/CD
À chaque push sur la branche main, GitHub Actions construit les images du backend et du frontend, les charge dans Minikube, applique les manifestes Kubernetes et vérifie les déploiements.

Pour que le workflow fonctionne, le runner auto-hébergé, Docker Desktop et Minikube doivent être actifs.
Sécurité
Ne pas publier les fichiers .env ou .env.k8s, ni les mots de passe et jetons d’accès. Les identifiants MinIO sont conservés dans un secret Kubernetes.
