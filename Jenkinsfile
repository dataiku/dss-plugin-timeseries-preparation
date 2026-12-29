pipeline {
   options {
        disableConcurrentBuilds()
   }
   agent { label 'dss-plugin-tests'}
   environment {
        PLUGIN_INTEGRATION_TEST_INSTANCE="$HOME/instance_config.json"
        UNIT_TEST_FILES_STATUS_CODE = sh(script: 'ls ./tests/*/unit/test*', returnStatus: true)
        INTEGRATION_TEST_FILES_STATUS_CODE = sh(script: 'ls ./tests/*/integration/test*', returnStatus: true)
   }
   stages {
      stage('Run Unit Tests') {
         when { environment name: 'UNIT_TEST_FILES_STATUS_CODE', value: "0"}
         steps {
            sh 'echo "Running unit tests"'
            catchError(stageResult: 'FAILURE') {
            sh """
               make unit-tests
               """
            }
            sh 'echo "Done with unit tests"'
         }
      }
      stage('Run Integration Matrix') {
         when { environment name: 'INTEGRATION_TEST_FILES_STATUS_CODE', value: "0"}
         steps {
            sh 'echo "Running integration matrix"'
            catchError(stageResult: 'FAILURE') {
            sh '''
               set -eu
               python3 -m venv .venv/integration
               .venv/integration/bin/python -m pip install --upgrade pip
               .venv/integration/bin/python -m pip install -r tests/python/integration/requirements.txt
               PATH="$PWD/.venv/integration/bin:$PATH" make plugin
               set -- dist/dss-plugin-*.zip
               test "$#" -eq 1
               flock "$HOME/dss-plugin-timeseries-preparation-integration.lock" \
                   .venv/integration/bin/python tests/python/integration/run_matrix.py \
                   --config "$PLUGIN_INTEGRATION_TEST_INSTANCE" \
                   --all-targets --plugin-archive "$1" \
                   --report-dir tests/allure_report/integration
               '''
            }
            sh 'echo "Done with integration matrix"'
         }
      }
   }
   post {
     always {
        script {
           def allureResults = [[path: 'tests/allure_report']]
           if (fileExists('tests/allure_report/integration')) {
               def matrixResults = sh(
                   script: 'find tests/allure_report/integration -type d -name allure | sort',
                   returnStdout: true
               ).trim()
               if (matrixResults) {
                   allureResults.addAll(matrixResults.readLines().collect { [path: it] })
               }
           }
           archiveArtifacts(
               artifacts: 'tests/allure_report/integration/**/*.log,' +
                          'tests/allure_report/integration/**/summary.json,' +
                          'tests/allure_report/integration/**/plugin-installation.json',
               allowEmptyArchive: true
           )
           allure([
                    includeProperties: false,
                    jdk: '',
                    properties: [],
                    reportBuildPolicy: 'ALWAYS',
                    results: allureResults
            ])

            def status = currentBuild.currentResult
            sh "file_name=\$(echo ${env.JOB_NAME} | tr '/' '-').status; touch \$file_name; echo \"${env.BUILD_URL};${env.CHANGE_TITLE};${env.CHANGE_AUTHOR};${env.CHANGE_URL};${env.BRANCH_NAME};${status};\" >> $HOME/daily-statuses/\$file_name"
            cleanWs()
        }
     }
   }
}
