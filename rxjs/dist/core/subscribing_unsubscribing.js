import { interval, Subject, Subscription, takeUntil, timer } from "rxjs";
const obs$ = interval(1000);
// Two ways of subscribe observable
// 1. Pass object
const objectPassSubscription = obs$.subscribe({
    next: (val) => console.log(val),
    error: (err) => console.error(err),
    complete: () => console.log('Done!'),
});
// 2. Just the next handler
const handlerSubscription = obs$.subscribe((val) => console.log(val));
setTimeout(() => {
    objectPassSubscription.unsubscribe();
    handlerSubscription.unsubscribe();
    console.log('Unsubscribe!');
}, 5000);
// Grouping subscriptions
const subs = new Subscription();
subs.add(interval(1000).subscribe((v) => console.log('A:', v)));
subs.add(timer(0, 1000).subscribe((v) => console.log('Timer:', v)));
subs.unsubscribe();
// Pro pattern: takeUntil
// The most popular pattern in Angular and other frameworks
const destroy$ = new Subject();
interval(1000)
    .pipe(takeUntil(destroy$))
    .subscribe((val) => console.log(val));
destroy$.next();
destroy$.complete();
//# sourceMappingURL=subscribing_unsubscribing.js.map