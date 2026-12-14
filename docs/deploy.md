# Fly.io에 배포하고 적대적 테스트 돌리기

실시간 점수 API(로그인·가입)를 Fly.io에 올리고, 같은 인스턴스에 `atoguard.redteam`으로 공격 시나리오를 넣어
실제로 얼마나 막는지 잽니다. 대시보드는 올리지 않습니다(필요하면 같은 이미지로 앱을 하나 더 만들면 됩니다).

> 이 인스턴스는 합성 데이터로 준비된 PoC입니다. 진짜 사용자 트래픽이 흐르는 서비스가 아니며,
> 적대적 테스트는 **본인이 배포한 이 인스턴스에만** 씁니다.

## 0. 준비

```bash
brew install flyctl
```

```bash
fly auth login
```

## 1. 앱 만들기

앱 이름은 Fly 전체에서 유일해야 합니다. 먼저 쓸 이름을 변수에 넣어 두면 아래 명령을 그대로 복사해 쓸 수 있습니다
(`ato-guard-myname` 부분만 바꾸세요. `<`, `>` 같은 기호를 넣으면 zsh가 오류를 냅니다).

```bash
export APP=ato-guard-myname
```

```bash
fly apps create "$APP"
```

**아래 명령은 모두 저장소 폴더(`ato-guard`) 안에서 실행합니다.** `fly deploy`는 실행한 폴더에서 `fly.toml`과
`Dockerfile`을 찾습니다. 다른 폴더에서 실행하면 `could not create a fly.toml from any machines` 오류가 납니다.

```bash
cd ato-guard
```

## 2. API 키 만들고 넣기

키는 `fly.toml`(공개 저장소)에 쓰지 않고 Fly secrets로 넣습니다. 같은 키를 적대적 테스트에서 쓰므로
터미널 환경변수에도 남겨 둡니다.

```bash
export ATO_API_KEY=$(openssl rand -hex 32)
```

```bash
fly secrets set ATO_API_KEY="$ATO_API_KEY" -a "$APP"
```

기기 바인딩(패스키·앱 서명과 같은 원리, README 참고)을 켜려면 기기 비밀값도 넣습니다. 적대적 테스트에서
진짜 사용자를 흉내 낼 때 같은 값이 필요하므로 저장소 밖 파일에 둡니다.

```bash
mkdir -p ~/.config/ato-guard && (umask 077; openssl rand -hex 32 > ~/.config/ato-guard/fly_device_key)
```

```bash
printf 'ATO_DEVICE_KEY=%s\n' "$(cat ~/.config/ato-guard/fly_device_key)" | fly secrets import --stage -a "$APP"
```

## 3. 배포 (머신 1대)

채점기는 상태를 메모리에 두므로 **머신을 1대만** 띄워야 합니다. 기본값(2대)이면 요청이 나뉘어
IP 급증 같은 규칙이 절반씩만 셉니다.

```bash
fly deploy --ha=false -a "$APP"
```

확인(키 없이 열려 있는 상태 확인 경로):

```bash
curl "https://$APP.fly.dev/health"
```

키 없이 `/v1/*`를 부르면 401이어야 합니다:

```bash
curl -s -o /dev/null -w "%{http_code}\n" -X POST "https://$APP.fly.dev/v1/logins" -H 'content-type: application/json' -d '{}'
```

## 4. 적대적 테스트

```bash
.venv/bin/python -m atoguard.redteam --url "https://$APP.fly.dev" --label fly --device-key-file ~/.config/ato-guard/fly_device_key
```

- 결과: `reports/redteam_fly.md` (건별 CSV는 같은 이름의 `.logins.csv`, `.signups.csv`, git에는 올리지 않음)
- 요청 약 1,500건. 한국에서 도쿄 리전까지 왕복 시간 때문에 로컬보다 오래 걸립니다(수 분).
- 머신이 멈춰 있으면 첫 요청에 켜지고 채점기 준비에 수십 초가 걸립니다. 스크립트가 `/health`로 기다립니다.
- API 키를 파일에 두었다면 `--key-file <파일>`로 줍니다. 로컬 DNS가 `fly.dev`를 못 찾으면 `--connect-ip <앱 IP>`를 씁니다.
- 노트북이 잠들면 네트워크가 끊겨 요청이 멈춥니다. 덮개를 열어 두거나 `caffeinate -i`를 앞에 붙여 실행하세요.

**24시간 안에 다시 돌릴 때**: 이벤트 시각을 서버 기준 지난 24시간에 배치하므로, 이전 실행의 기록과 시각이 겹쳐
409가 납니다. 머신을 재시작해 상태를 비운 뒤 돌리세요.

```bash
fly apps restart "$APP"
```

## 5. 정리

쓰지 않을 때는 트래픽이 없으면 자동으로 멈춥니다(`auto_stop_machines = "stop"`). 완전히 지우려면:

```bash
fly apps destroy "$APP"
```

요금은 머신이 켜져 있는 시간만큼 붙습니다. 정확한 금액은 Fly.io 요금 페이지에서 확인하세요.

## 알아 둘 점

- **재시작하면 상태가 초기화됩니다.** 사용자 평소 패턴과 IP 기록이 합성 데이터 앞 30일로 돌아갑니다.
  실서비스라면 Redis 같은 공유 저장소에 둬야 합니다.
- **인증은 API 키 하나뿐입니다.** 키를 아는 사람은 누구나 부를 수 있습니다. 호출 횟수 제한도 없습니다.
- **판정만 내립니다.** 이 API는 로그인을 실제로 막지 않습니다. 실제 로그인 서버가 응답의 `decision`을 보고
  OTP를 요구하거나 막아야 합니다.
