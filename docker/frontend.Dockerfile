# syntax=docker/dockerfile:1
# Frontend image template. Not built or run yet (see README roadmap, phase M7).
#
# The React application is not scaffolded yet, so this Dockerfile currently
# only defines the runtime base. Once frontend/package.json exists, the build
# should follow this shape:
#
#   FROM node:22-alpine AS build
#   WORKDIR /app
#   COPY frontend/package*.json ./
#   RUN npm ci
#   COPY frontend ./
#   RUN npm run build
#
#   FROM nginx:1.27-alpine AS runtime
#   COPY --from=build /app/dist /usr/share/nginx/html
#   EXPOSE 80
FROM node:22-alpine AS placeholder

WORKDIR /app

# No application source to copy yet.
CMD ["node", "-e", "console.log('frontend image scaffold: React app not scaffolded yet')"]