@echo off
rem Commit and push any further code changes on the experiments-and-release branch. Output also in git_push_log.txt
cd /d "%~dp0"
(
git checkout experiments-and-release
git add -A
git status --short
git commit -F commit_msg.txt
git push
git log --oneline -3
) > git_push_log.txt 2>&1
type git_push_log.txt
pause
